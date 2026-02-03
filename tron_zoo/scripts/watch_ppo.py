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
    return agent, env, checkpoint.global_step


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
    model_step = 0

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
