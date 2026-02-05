from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
from torch.distributions.categorical import Categorical

from tron_zoo.rl.args import add_env_override_args
from tron_zoo.rl.checkpointing import Checkpoint, find_latest_checkpoint, load_checkpoint
from tron_zoo.rl.env_config import from_checkpoint as env_config_from_checkpoint
from tron_zoo.rl.envs import build_parallel_env
from tron_zoo.rl.models import ActorCritic, NoisyDuelingDistributionalNetwork, load_actor_critic_state
from tron_zoo.rl.visualization import ObservationViewer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None, help="path to a specific checkpoint file")
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="directory to watch for checkpoints (defaults to runs/**/checkpoints)",
    )
    parser.add_argument("--poll-seconds", type=float, default=2.0, help="how often to check for new checkpoints")
    parser.add_argument("--episodes", type=int, default=0, help="number of episodes to run (0 = infinite)")
    parser.add_argument("--device", type=str, default=None, help="torch device override (e.g. cpu, cuda)")
    parser.add_argument("--stochastic", action="store_true", help="sample actions instead of argmax")
    parser.add_argument("--render", choices=["human", "none"], default="human", help="render mode")
    parser.add_argument("--show-obs", dest="show_obs", action="store_true", help="show per-agent observation images")
    parser.add_argument("--no-show-obs", dest="show_obs", action="store_false",
                        help="disable per-agent observation images")
    parser.set_defaults(show_obs=True)
    parser.add_argument(
        "--obs-scale",
        type=int,
        default=None,
        help="scale factor for observation images (defaults to env cell size)",
    )
    parser.add_argument("--seed", type=int, default=None, help="seed override for evaluation")
    parser.add_argument(
        "--algo",
        choices=["auto", "ppo", "rainbow"],
        default="auto",
        help="force which algorithm to load (auto tries to infer from checkpoint)",
    )
    parser.add_argument("--n-atoms", type=int, default=None, help="override rainbow atom count")
    parser.add_argument("--v-min", type=float, default=None, help="override rainbow minimum return")
    parser.add_argument("--v-max", type=float, default=None, help="override rainbow maximum return")
    add_env_override_args(parser)
    return parser.parse_args()


def _infer_algo(checkpoint: Checkpoint, forced: str) -> str:
    if forced != "auto":
        return forced
    state_keys = checkpoint.agent_state_dict.keys()
    if any(key.startswith("actor.") or key.startswith("critic.") for key in state_keys):
        return "ppo"
    if any("advantage_head" in key or "value_head" in key for key in state_keys):
        return "rainbow"
    if "n_atoms" in checkpoint.args or "v_min" in checkpoint.args or "v_max" in checkpoint.args:
        return "rainbow"
    return "ppo"


def _checkpoint_value(checkpoint: Checkpoint, key: str, fallback: float | int) -> float | int:
    if key in checkpoint.args:
        return checkpoint.args[key]
    return fallback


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

    algo = _infer_algo(checkpoint, args.algo)
    if algo == "ppo":
        agent = ActorCritic(obs_space, action_space).to(device)
        load_actor_critic_state(agent, checkpoint.agent_state_dict)
    elif algo == "rainbow":
        n_atoms = int(args.n_atoms) if args.n_atoms is not None else int(_checkpoint_value(checkpoint, "n_atoms", 51))
        v_min = float(args.v_min) if args.v_min is not None else float(_checkpoint_value(checkpoint, "v_min", -10.0))
        v_max = float(args.v_max) if args.v_max is not None else float(_checkpoint_value(checkpoint, "v_max", 10.0))
        agent = NoisyDuelingDistributionalNetwork(obs_space, action_space, n_atoms, v_min, v_max).to(device)
        agent.load_state_dict(checkpoint.agent_state_dict)
    else:
        raise ValueError(f"Unsupported algo: {algo}")

    agent.eval()
    return agent, env, env_config, checkpoint.global_step, algo


def _select_action(
    agent: ActorCritic | NoisyDuelingDistributionalNetwork,
    obs: np.ndarray,
    device: torch.device,
    stochastic: bool,
    algo: str,
) -> int:
    obs_t = torch.as_tensor(obs, device=device).unsqueeze(0)
    with torch.no_grad():
        if algo == "ppo":
            action = agent.act(obs_t, stochastic=stochastic)
        else:
            q_dist = agent(obs_t)
            q_values = torch.sum(q_dist * agent.support, dim=2)
            if stochastic:
                action = Categorical(logits=q_values).sample()
            else:
                action = torch.argmax(q_values, dim=1)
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
    algo = "ppo"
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
                agent, env, env_config, model_step, algo = _load_agent_and_env(latest, args, device)
                last_path, last_mtime = latest, mtime
                print(f"Loaded checkpoint: {latest} (algo={algo}, global_step={model_step})")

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
                agent_id: _select_action(agent, obs[agent_id], device, args.stochastic, algo)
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
