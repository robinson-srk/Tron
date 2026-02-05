from __future__ import annotations

import argparse
import os
import time
from collections import deque
from distutils.util import strtobool

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

try:
    import gymnasium as gym
except ImportError:  # pragma: no cover
    import gym  # type: ignore

from tron_zoo.rl.args import add_env_args, add_experiment_args
from tron_zoo.rl.checkpointing import save_checkpoint
from tron_zoo.rl.env_config import from_args as env_config_from_args
from tron_zoo.rl.envs import build_vec_env
from tron_zoo.rl.models import ActorCritic
from tron_zoo.rl.utils import build_run_name, set_seed


def finalize_args(args: argparse.Namespace) -> argparse.Namespace:
    if getattr(args, "single_player", False):
        args.num_agents = 1
    if args.num_envs % args.num_agents != 0:
        raise ValueError("--num-envs must be divisible by --num-agents.")
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    return args


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    # fmt: off
    parser = argparse.ArgumentParser()
    add_experiment_args(parser, os.path.basename(__file__).rstrip(".py"))
    add_env_args(parser)

    # Algorithm specific arguments
    parser.add_argument("--total-timesteps", type=int, default=20_000_000,
                        help="total timesteps of the experiments")
    parser.add_argument("--learning-rate", type=float, default=1e-3,
                        help="the learning rate of the optimizer")
    parser.add_argument("--num-envs", type=int, default=16,
                        help="the number of parallel agent environments")
    parser.add_argument("--num-steps", type=int, default=128,
                        help="the number of steps to run in each environment per policy rollout")
    parser.add_argument("--anneal-lr", type=lambda x: bool(strtobool(x)), default=True, nargs="?",
                        const=True, help="toggle learning rate annealing")
    parser.add_argument("--gamma", type=float, default=0.99, help="the discount factor gamma")
    parser.add_argument("--gae-lambda", type=float, default=0.95,
                        help="the lambda for the general advantage estimation")
    parser.add_argument("--num-minibatches", type=int, default=4, help="the number of mini-batches")
    parser.add_argument("--update-epochs", type=int, default=4, help="the K epochs to update the policy")
    parser.add_argument("--norm-adv", type=lambda x: bool(strtobool(x)), default=True, nargs="?",
                        const=True, help="toggle advantage normalization")
    parser.add_argument("--clip-coef", type=float, default=0.1,
                        help="the surrogate clipping coefficient")
    parser.add_argument("--clip-vloss", type=lambda x: bool(strtobool(x)), default=True, nargs="?",
                        const=True, help="toggle clipped value loss")
    parser.add_argument("--ent-coef", type=float, default=0.01, help="coefficient of the entropy")
    parser.add_argument("--vf-coef", type=float, default=0.5, help="coefficient of the value function")
    parser.add_argument("--max-grad-norm", type=float, default=0.5,
                        help="the maximum norm for the gradient clipping")
    parser.add_argument("--target-kl", type=float, default=None,
                        help="the target KL divergence threshold")
    parser.add_argument("--save-interval", type=int, default=50,
                        help="save a checkpoint every N updates (0 disables saving)")
    parser.add_argument("--checkpoint-dir", type=str, default=None,
                        help="directory to save checkpoints (defaults to runs/<run_name>/checkpoints)")
    # fmt: on

    args = parser.parse_args(argv)
    return finalize_args(args)


def train(args: argparse.Namespace, trial: object | None = None, report_interval: int | None = None) -> float:
    args = finalize_args(args)
    pruned = False
    optuna = None
    if trial is not None:
        try:
            import optuna  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Optuna must be installed to use trial support.") from exc

    run_name = build_run_name("tron_cycles_v0", args.exp_name, args.seed)
    checkpoint_dir = args.checkpoint_dir or os.path.join("runs", run_name, "checkpoints")
    if args.save_interval > 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    set_seed(args.seed, args.torch_deterministic)

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    env_config = env_config_from_args(args, "rgb_array" if args.capture_video else None)
    config_payload = env_config.to_payload()
    envs = build_vec_env(
        env_config.to_tron_config(),
        env_config.frame_stack,
        args.num_envs,
        args.num_agents,
        args.capture_video,
    )
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"

    agent = ActorCritic(envs.single_observation_space, envs.single_action_space).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)

    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset()
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)
    episode_returns = np.zeros(args.num_envs, dtype=np.float32)
    episode_lengths = np.zeros(args.num_envs, dtype=np.int32)
    recent_lengths: deque[float] = deque(maxlen=100)
    num_updates = args.total_timesteps // args.batch_size
    report_every = report_interval if report_interval is not None else args.batch_size
    next_report_step = report_every if report_every and report_every > 0 else None

    try:
        for update in range(1, num_updates + 1):
            if args.anneal_lr:
                frac = 1.0 - (update - 1.0) / num_updates
                lrnow = frac * args.learning_rate
                optimizer.param_groups[0]["lr"] = lrnow

            for step in range(args.num_steps):
                global_step += args.num_envs
                obs[step] = next_obs
                dones[step] = next_done

                with torch.no_grad():
                    action, logprob, _, value = agent.get_action_and_value(next_obs)
                    values[step] = value.flatten()
                actions[step] = action
                logprobs[step] = logprob

                next_obs, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
                done = np.logical_or(terminated, truncated)
                reward = np.asarray(reward, dtype=np.float32)
                rewards[step] = torch.tensor(reward).to(device).view(-1)
                next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(done).to(device)

                episode_returns += reward
                episode_lengths += 1
                for idx, is_done in enumerate(done):
                    if is_done:
                        player_idx = idx % args.num_agents
                        writer.add_scalar(
                            f"charts/episodic_return-player{player_idx}", episode_returns[idx], global_step
                        )
                        writer.add_scalar(
                            f"charts/episodic_length-player{player_idx}", episode_lengths[idx], global_step
                        )
                        recent_lengths.append(float(episode_lengths[idx]))
                        episode_returns[idx] = 0.0
                        episode_lengths[idx] = 0

            with torch.no_grad():
                next_value = agent.get_value(next_obs).reshape(1, -1)
                advantages = torch.zeros_like(rewards).to(device)
                lastgaelam = 0
                for t in reversed(range(args.num_steps)):
                    if t == args.num_steps - 1:
                        nextnonterminal = 1.0 - next_done
                        nextvalues = next_value
                    else:
                        nextnonterminal = 1.0 - dones[t + 1]
                        nextvalues = values[t + 1]
                    delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                    advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                returns = advantages + values

            b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
            b_logprobs = logprobs.reshape(-1)
            b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
            b_advantages = advantages.reshape(-1)
            b_returns = returns.reshape(-1)
            b_values = values.reshape(-1)

            b_inds = np.arange(args.batch_size)
            clipfracs: list[float] = []
            for _ in range(args.update_epochs):
                np.random.shuffle(b_inds)
                for start in range(0, args.batch_size, args.minibatch_size):
                    end = start + args.minibatch_size
                    mb_inds = b_inds[start:end]

                    _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                        b_obs[mb_inds], b_actions.long()[mb_inds]
                    )
                    logratio = newlogprob - b_logprobs[mb_inds]
                    ratio = logratio.exp()

                    with torch.no_grad():
                        old_approx_kl = (-logratio).mean()
                        approx_kl = ((ratio - 1) - logratio).mean()
                        clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                    mb_advantages = b_advantages[mb_inds]
                    if args.norm_adv:
                        mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                    pg_loss1 = -mb_advantages * ratio
                    pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    newvalue = newvalue.view(-1)
                    if args.clip_vloss:
                        v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                        v_clipped = b_values[mb_inds] + torch.clamp(
                            newvalue - b_values[mb_inds], -args.clip_coef, args.clip_coef
                        )
                        v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                        v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                    else:
                        v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                    entropy_loss = entropy.mean()
                    loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                    optimizer.step()

                if args.target_kl is not None and approx_kl > args.target_kl:
                    break

            y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
            var_y = np.var(y_true)
            explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

            writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
            writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
            writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
            writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
            writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
            writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
            writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
            writer.add_scalar("losses/explained_variance", explained_var, global_step)
            writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

            if next_report_step is not None and global_step >= next_report_step and recent_lengths and trial is not None:
                score = float(np.mean(recent_lengths))
                trial.report(score, global_step)
                if trial.should_prune():
                    pruned = True
                    raise optuna.TrialPruned()
                next_report_step += report_every

            if args.save_interval > 0 and update % args.save_interval == 0:
                step_path = os.path.join(checkpoint_dir, f"ckpt_{global_step}.pt")
                latest_path = os.path.join(checkpoint_dir, "latest.pt")
                save_checkpoint(step_path, agent, optimizer, args, config_payload, global_step, run_name)
                save_checkpoint(latest_path, agent, optimizer, args, config_payload, global_step, run_name)
    finally:
        envs.close()
        if args.save_interval > 0 and not pruned:
            final_path = os.path.join(checkpoint_dir, "final.pt")
            save_checkpoint(final_path, agent, optimizer, args, config_payload, global_step, run_name)
        writer.close()

    return float(np.mean(recent_lengths)) if recent_lengths else -1e9


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
