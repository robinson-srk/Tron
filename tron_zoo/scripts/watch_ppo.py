from __future__ import annotations

import argparse
import glob
import os
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.distributions.categorical import Categorical
from distutils.util import strtobool

import supersuit as ss
from pettingzoo.utils.conversions import aec_to_parallel

from tron_zoo.envs.tron_cycles_v0.config import TronConfig
from tron_zoo.envs.tron_cycles_v0.env import TronCyclesEnv
from tron_zoo.scripts.train_ppo import Agent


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
    parser.add_argument("--seed", type=int, default=None, help="seed override for evaluation")
    parser.add_argument("--width", type=int, default=None, help="override width from checkpoint")
    parser.add_argument("--height", type=int, default=None, help="override height from checkpoint")
    parser.add_argument("--num-agents", type=int, default=None, help="override num agents from checkpoint")
    parser.add_argument("--max-steps", type=int, default=None, help="override max steps from checkpoint")
    parser.add_argument("--frame-stack", type=int, default=None, help="override frame stack from checkpoint")
    parser.add_argument("--ego-obs", type=lambda x: bool(strtobool(x)), default=None, nargs="?",
                        const=True, help="override ego-centric observations")
    return parser.parse_args()


def _latest_checkpoint_in_dir(checkpoint_dir: str) -> str | None:
    latest_path = os.path.join(checkpoint_dir, "latest.pt")
    if os.path.isfile(latest_path):
        return latest_path

    candidates = []
    for path in glob.glob(os.path.join(checkpoint_dir, "*.pt")):
        if path.endswith(".tmp"):
            continue
        candidates.append(path)
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


def _find_latest_checkpoint(checkpoint: str | None, checkpoint_dir: str | None) -> str | None:
    if checkpoint:
        return checkpoint if os.path.isfile(checkpoint) else None
    if checkpoint_dir:
        return _latest_checkpoint_in_dir(checkpoint_dir)

    candidates = []
    for path in glob.glob(os.path.join("runs", "**", "checkpoints"), recursive=True):
        ckpt = _latest_checkpoint_in_dir(path)
        if ckpt:
            candidates.append(ckpt)
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


def _get_value(override: int | None, config: dict, args: dict, key: str, default: int) -> int:
    if override is not None:
        return override
    if key in config:
        return int(config[key])
    if key in args:
        return int(args[key])
    return default


def _get_flag(override: bool | None, config: dict, args: dict, key: str, default: bool) -> bool:
    if override is not None:
        return bool(override)
    if key in config:
        return bool(config[key])
    if key in args:
        return bool(args[key])
    return default


def _build_env(cfg: TronConfig, frame_stack: int) -> object:
    aec_env = TronCyclesEnv(cfg)
    parallel_env = aec_to_parallel(aec_env)
    if frame_stack > 1:
        parallel_env = ss.frame_stack_v1(parallel_env, frame_stack)
    if not cfg.ego_centric_obs:
        parallel_env = ss.agent_indicator_v0(parallel_env, type_only=False)
    return parallel_env


def _load_agent_and_env(path: str, args: argparse.Namespace, device: torch.device):
    checkpoint = torch.load(path, map_location=device)
    config = checkpoint.get("config", {})
    saved_args = checkpoint.get("args", {})

    width = _get_value(args.width, config, saved_args, "width", 15)
    height = _get_value(args.height, config, saved_args, "height", 15)
    num_agents = _get_value(args.num_agents, config, saved_args, "num_agents", 2)
    max_steps = _get_value(args.max_steps, config, saved_args, "max_steps", 200)
    frame_stack = _get_value(args.frame_stack, config, saved_args, "frame_stack", 1)
    ego_obs = _get_flag(args.ego_obs, config, saved_args, "ego_centric_obs", False)

    render_mode = None if args.render == "none" else "human"
    seed = args.seed if args.seed is not None else config.get("seed", None)
    fps = int(config.get("fps", TronConfig.fps))
    cell_size = int(config.get("cell_size", TronConfig.cell_size))

    cfg = TronConfig(
        width=width,
        height=height,
        num_agents=num_agents,
        max_steps=max_steps,
        seed=seed,
        render_mode=render_mode,
        fps=fps,
        cell_size=cell_size,
        ego_centric_obs=ego_obs,
    )

    env = _build_env(cfg, frame_stack)
    obs_space = env.observation_space(env.possible_agents[0])
    action_space = env.action_space(env.possible_agents[0])
    dummy_env = SimpleNamespace(
        single_observation_space=obs_space,
        single_action_space=action_space,
    )

    agent = Agent(dummy_env).to(device)
    agent.load_state_dict(checkpoint["agent_state_dict"])
    agent.eval()
    global_step = int(checkpoint.get("global_step", 0))
    return agent, env, global_step


def _select_action(agent: Agent, obs: np.ndarray, device: torch.device, stochastic: bool) -> int:
    obs_t = torch.as_tensor(obs, device=device).unsqueeze(0)
    with torch.no_grad():
        hidden = agent._encode(obs_t)
        logits = agent.actor(hidden)
        if stochastic:
            action = Categorical(logits=logits).sample()
        else:
            action = torch.argmax(logits, dim=1)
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
    model_step = 0

    episode = 0
    while args.episodes == 0 or episode < args.episodes:
        now = time.time()
        if now - last_check >= args.poll_seconds:
            last_check = now
            latest = _find_latest_checkpoint(args.checkpoint, args.checkpoint_dir)
            if latest is None:
                print("No checkpoint found yet. Waiting...")
                time.sleep(args.poll_seconds)
                continue
            mtime = os.path.getmtime(latest)
            if latest != last_path or mtime != last_mtime:
                if env is not None:
                    env.close()
                agent, env, model_step = _load_agent_and_env(latest, args, device)
                last_path, last_mtime = latest, mtime
                print(f"Loaded checkpoint: {latest} (global_step={model_step})")

        if agent is None or env is None:
            time.sleep(args.poll_seconds)
            continue

        obs, _ = env.reset(seed=args.seed)
        episode_rewards = {agent_id: 0.0 for agent_id in env.possible_agents}
        steps = 0
        while env.agents:
            action_dict = {
                agent_id: _select_action(agent, obs[agent_id], device, args.stochastic)
                for agent_id in env.agents
            }
            obs, rewards, terminations, truncations, _ = env.step(action_dict)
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
