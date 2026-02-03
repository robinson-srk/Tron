from __future__ import annotations

import argparse
import os
import random
import time
from distutils.util import strtobool

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical
from torch.utils.tensorboard import SummaryWriter

try:
    import gymnasium as gym
except ImportError:  # pragma: no cover
    import gym  # type: ignore

import supersuit as ss
from pettingzoo.utils.conversions import aec_to_parallel

from tron_zoo.envs.tron_cycles_v0.config import TronConfig
from tron_zoo.envs.tron_cycles_v0.env import TronCyclesEnv


def parse_args() -> argparse.Namespace:
    # fmt: off
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", type=str, default=os.path.basename(__file__).rstrip(".py"),
                        help="the name of this experiment")
    parser.add_argument("--seed", type=int, default=1, help="seed of the experiment")
    parser.add_argument("--torch-deterministic", type=lambda x: bool(strtobool(x)), default=True, nargs="?",
                        const=True, help="if toggled, torch.backends.cudnn.deterministic=True")
    parser.add_argument("--cuda", type=lambda x: bool(strtobool(x)), default=True, nargs="?",
                        const=True, help="if toggled, cuda will be enabled by default")
    parser.add_argument("--capture-video", type=lambda x: bool(strtobool(x)), default=False, nargs="?",
                        const=True, help="whether to capture videos of the agent performances")

    # Environment settings
    parser.add_argument("--width", type=int, default=15, help="grid width")
    parser.add_argument("--height", type=int, default=15, help="grid height")
    parser.add_argument("--num-agents", type=int, default=2, help="number of agents per env")
    parser.add_argument("--max-steps", type=int, default=200, help="max steps per episode")
    parser.add_argument("--frame-stack", type=int, default=1, help="number of frames to stack")
    parser.add_argument("--ego-obs", type=lambda x: bool(strtobool(x)), default=False, nargs="?",
                        const=True, help="use ego-centric observations and disable agent indicators")

    # Algorithm specific arguments
    parser.add_argument("--total-timesteps", type=int, default=2_000_000,
                        help="total timesteps of the experiments")
    parser.add_argument("--learning-rate", type=float, default=2.5e-4,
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
    parser.add_argument("--save-interval", type=int, default=10,
                        help="save a checkpoint every N updates (0 disables saving)")
    parser.add_argument("--checkpoint-dir", type=str, default=None,
                        help="directory to save checkpoints (defaults to runs/<run_name>/checkpoints)")
    # fmt: on

    args = parser.parse_args()
    if args.num_envs % args.num_agents != 0:
        raise ValueError("--num-envs must be divisible by --num-agents.")
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    return args


def layer_init(layer: nn.Module, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Module:
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def _infer_obs_scale(space: gym.spaces.Space) -> torch.Tensor | None:
    if not isinstance(space, gym.spaces.Box):
        return None
    high = np.asarray(space.high)
    if high.ndim == 0:
        return torch.tensor(float(high), dtype=torch.float32)
    if high.ndim >= 3:
        channel_high = high.reshape(-1, high.shape[-1]).max(axis=0)
        return torch.tensor(channel_high, dtype=torch.float32)
    return torch.tensor(float(high.max()), dtype=torch.float32)


class Agent(nn.Module):
    def __init__(self, envs) -> None:
        super().__init__()
        obs_shape = envs.single_observation_space.shape
        in_channels = obs_shape[2]
        obs_scale = _infer_obs_scale(envs.single_observation_space)
        if obs_scale is not None:
            self.register_buffer("obs_scale", obs_scale)
        else:
            self.obs_scale = None
        self.network = nn.Sequential(
            layer_init(nn.Conv2d(in_channels, 32, 3, stride=1)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 3, stride=2)),
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, obs_shape[0], obs_shape[1], obs_shape[2])
            n_flat = self.network(dummy.permute(0, 3, 1, 2)).shape[1]
        self.fc = nn.Sequential(
            layer_init(nn.Linear(n_flat, 512)),
            nn.ReLU(),
        )
        self.actor = layer_init(nn.Linear(512, envs.single_action_space.n), std=0.01)
        self.critic = layer_init(nn.Linear(512, 1), std=1)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        if self.obs_scale is not None:
            scale = self.obs_scale
            if scale.numel() == 1:
                x = x / scale
            else:
                x = x / scale.view(1, 1, 1, -1)
        x = self.network(x.permute((0, 3, 1, 2)))
        return self.fc(x)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(self._encode(x))

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor | None = None):
        hidden = self._encode(x)
        logits = self.actor(hidden)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(hidden)


def build_env(args: argparse.Namespace):
    render_mode = "rgb_array" if args.capture_video else None
    config = TronConfig(
        width=args.width,
        height=args.height,
        num_agents=args.num_agents,
        max_steps=args.max_steps,
        seed=None,
        render_mode=render_mode,
        ego_centric_obs=args.ego_obs,
    )
    aec_env = TronCyclesEnv(config)
    parallel_env = aec_to_parallel(aec_env)

    if args.frame_stack > 1:
        parallel_env = ss.frame_stack_v1(parallel_env, args.frame_stack)
    if not args.ego_obs:
        parallel_env = ss.agent_indicator_v0(parallel_env, type_only=False)
    vec_env = ss.pettingzoo_env_to_vec_env_v1(parallel_env)
    base_envs = args.num_envs // args.num_agents
    vec_envs = ss.concat_vec_envs_v1(vec_env, base_envs, num_cpus=0, base_class="gymnasium")
    vec_envs.single_observation_space = vec_envs.observation_space
    vec_envs.single_action_space = vec_envs.action_space
    vec_envs.is_vector_env = True
    if args.capture_video:
        vec_envs = gym.wrappers.vector.RecordVideo(vec_envs, "videos")
    return vec_envs


def _save_checkpoint(path: str, agent: nn.Module, optimizer: optim.Optimizer, args: argparse.Namespace,
                     config: dict[str, object], global_step: int, run_name: str) -> None:
    payload = {
        "agent_state_dict": agent.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "args": vars(args),
        "config": config,
        "global_step": global_step,
        "run_name": run_name,
        "timestamp": time.time(),
    }
    tmp_path = f"{path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def main() -> None:
    args = parse_args()
    run_name = f"tron_cycles_v0__{args.exp_name}__{args.seed}__{int(time.time())}"
    checkpoint_dir = args.checkpoint_dir or os.path.join("runs", run_name, "checkpoints")
    if args.save_interval > 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    config_payload = {
        "width": args.width,
        "height": args.height,
        "num_agents": args.num_agents,
        "max_steps": args.max_steps,
        "seed": None,
        "render_mode": "rgb_array" if args.capture_video else None,
        "ego_centric_obs": args.ego_obs,
        "fps": TronConfig.fps,
        "cell_size": TronConfig.cell_size,
        "frame_stack": args.frame_stack,
    }

    envs = build_env(args)
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"

    agent = Agent(envs).to(device)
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
    num_updates = args.total_timesteps // args.batch_size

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

        if args.save_interval > 0 and update % args.save_interval == 0:
            step_path = os.path.join(checkpoint_dir, f"ckpt_{global_step}.pt")
            latest_path = os.path.join(checkpoint_dir, "latest.pt")
            _save_checkpoint(step_path, agent, optimizer, args, config_payload, global_step, run_name)
            _save_checkpoint(latest_path, agent, optimizer, args, config_payload, global_step, run_name)

    envs.close()
    if args.save_interval > 0:
        final_path = os.path.join(checkpoint_dir, "final.pt")
        _save_checkpoint(final_path, agent, optimizer, args, config_payload, global_step, run_name)
    writer.close()


if __name__ == "__main__":
    main()
