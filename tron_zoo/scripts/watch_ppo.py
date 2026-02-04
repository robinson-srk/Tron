from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

from tron_zoo.rl.args import add_env_override_args
from tron_zoo.rl.checkpointing import find_latest_checkpoint, load_checkpoint
from tron_zoo.rl.env_config import from_checkpoint as env_config_from_checkpoint
from tron_zoo.rl.envs import build_parallel_env
from tron_zoo.rl.models import ActorCritic, load_actor_critic_state


def _obs_to_rgb(obs: np.ndarray) -> np.ndarray | None:
    if obs is None:
        return None
    arr = np.asarray(obs)
    if arr.ndim == 2:
        rgb = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3:
        height, width, channels = arr.shape
        if channels >= 3 and channels % 3 == 0:
            start = channels - 3
            rgb = arr[:, :, start:start + 3]
        elif channels >= 3:
            rgb = arr[:, :, :3]
        elif channels == 1:
            rgb = np.repeat(arr[:, :, :1], 3, axis=2)
        else:
            rgb = np.zeros((height, width, 3), dtype=arr.dtype)
    else:
        return None

    if rgb.dtype != np.uint8:
        max_val = float(np.nanmax(rgb)) if rgb.size > 0 else 0.0
        if max_val <= 1.0:
            rgb = rgb * 255.0
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return rgb


class ObservationViewer:
    def __init__(self, agent_ids: list[str], scale: int) -> None:
        try:
            import tkinter as tk
            from PIL import Image, ImageTk
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"Observation viewer unavailable: {exc}") from exc

        self._tk = tk
        self._Image = Image
        self._ImageTk = ImageTk
        self._scale = max(1, int(scale))
        self._root = tk.Tk()
        self._root.title("Tron observations")
        self._labels: dict[str, tk.Label] = {}
        self._photos: dict[str, ImageTk.PhotoImage] = {}

        for col, agent_id in enumerate(agent_ids):
            frame = tk.Frame(self._root)
            frame.grid(row=0, column=col, padx=6, pady=6)
            title = tk.Label(frame, text=agent_id)
            title.pack()
            label = tk.Label(frame)
            label.pack()
            self._labels[agent_id] = label

        self._root.protocol("WM_DELETE_WINDOW", self.close)
        self._root.update_idletasks()
        self._root.update()

    def update(self, observations: dict[str, np.ndarray]) -> bool:
        if not self._root.winfo_exists():
            return False
        try:
            for agent_id, obs in observations.items():
                label = self._labels.get(agent_id)
                if label is None:
                    continue
                rgb = _obs_to_rgb(obs)
                if rgb is None:
                    continue
                image = self._Image.fromarray(rgb)
                if self._scale != 1:
                    image = image.resize(
                        (image.width * self._scale, image.height * self._scale),
                        resample=self._Image.NEAREST,
                    )
                photo = self._ImageTk.PhotoImage(image)
                label.configure(image=photo)
                self._photos[agent_id] = photo
            self._root.update_idletasks()
            self._root.update()
        except self._tk.TclError:
            return False
        return True

    def close(self) -> None:
        try:
            if self._root.winfo_exists():
                self._root.destroy()
        except Exception:
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None, help="path to a specific checkpoint file")
    parser.add_argument("--checkpoint-dir", type=str, default=None,
                        help="directory to watch for checkpoints (defaults to runs/**/checkpoints)")
    parser.add_argument("--poll-seconds", type=float, default=2.0, help="how often to check for new checkpoints")
    parser.add_argument("--episodes", type=int, default=0, help="number of episodes to run (0 = infinite)")
    parser.add_argument("--device", type=str, default=None, help="torch device override (e.g. cpu, cuda)")
    parser.add_argument("--stochastic", action="store_true", help="sample actions instead of argmax")
    parser.add_argument("--render", choices=["human", "none"], default="human", help="render mode")
    parser.add_argument("--show-obs", dest="show_obs", action="store_true",
                        help="show per-agent observation images")
    parser.add_argument("--no-show-obs", dest="show_obs", action="store_false",
                        help="disable per-agent observation images")
    parser.set_defaults(show_obs=True)
    parser.add_argument("--obs-scale", type=int, default=None,
                        help="scale factor for observation images (defaults to env cell size)")
    parser.add_argument("--seed", type=int, default=None, help="seed override for evaluation")
    add_env_override_args(parser)
    return parser.parse_args()


def _load_agent_and_env(path: str, args: argparse.Namespace, device: torch.device):
    checkpoint = load_checkpoint(path, device)
    render_mode = None if args.render == "none" else "human"
    env_config = env_config_from_checkpoint(
        args,
        checkpoint.config,
        checkpoint.args,
        render_mode=render_mode,
        seed_override=args.seed,
    )

    env = build_parallel_env(env_config.to_tron_config(), env_config.frame_stack)
    obs_space = env.observation_space(env.possible_agents[0])
    action_space = env.action_space(env.possible_agents[0])

    agent = ActorCritic(obs_space, action_space).to(device)
    load_actor_critic_state(agent, checkpoint.agent_state_dict)
    agent.eval()
    return agent, env, env_config, checkpoint.global_step


def _select_action(agent: ActorCritic, obs: np.ndarray, device: torch.device, stochastic: bool) -> int:
    obs_t = torch.as_tensor(obs, device=device).unsqueeze(0)
    with torch.no_grad():
        action = agent.act(obs_t, stochastic=stochastic)
    return int(action.item())


def main() -> None:
    args = parse_args()
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    last_path = None
    last_mtime = None
    last_check = 0.0
    agent = None
    env = None
    env_config = None
    model_step = 0
    viewer: ObservationViewer | None = None

    episode = 0
    while args.episodes == 0 or episode < args.episodes:
        now = time.time()
        if now - last_check >= args.poll_seconds:
            last_check = now
            latest = find_latest_checkpoint(args.checkpoint, args.checkpoint_dir)
            if latest is None:
                print("No checkpoint found yet. Waiting...")
                time.sleep(args.poll_seconds)
                continue
            mtime = os.path.getmtime(latest)
            if latest != last_path or mtime != last_mtime:
                if env is not None:
                    env.close()
                if viewer is not None:
                    viewer.close()
                    viewer = None
                agent, env, env_config, model_step = _load_agent_and_env(latest, args, device)
                last_path, last_mtime = latest, mtime
                print(f"Loaded checkpoint: {latest} (global_step={model_step})")

        if agent is None or env is None:
            time.sleep(args.poll_seconds)
            continue

        if viewer is None and args.show_obs:
            assert env_config is not None
            obs_scale = args.obs_scale or env_config.cell_size
            try:
                viewer = ObservationViewer(env.possible_agents, obs_scale)
            except RuntimeError as exc:
                print(f"{exc}. Continuing without observation viewer.")
                viewer = None

        obs, _ = env.reset(seed=args.seed)
        if viewer is not None:
            if not viewer.update(obs):
                viewer = None
        episode_rewards = {agent_id: 0.0 for agent_id in env.possible_agents}
        steps = 0
        while env.agents:
            action_dict = {
                agent_id: _select_action(agent, obs[agent_id], device, args.stochastic)
                for agent_id in env.agents
            }
            obs, rewards, terminations, truncations, _ = env.step(action_dict)
            if viewer is not None:
                if not viewer.update(obs):
                    viewer = None
            for agent_id, reward in rewards.items():
                episode_rewards[agent_id] += float(reward)
            steps += 1
            if all(terminations.get(a, False) or truncations.get(a, False) for a in terminations):
                break

        episode += 1
        summary = ", ".join(f"{k}: {v:+.2f}" for k, v in episode_rewards.items())
        print(f"Episode {episode} finished in {steps} steps | {summary} | model_step={model_step}")


if __name__ == "__main__":
    main()
