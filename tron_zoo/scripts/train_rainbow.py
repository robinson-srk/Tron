from __future__ import annotations

import argparse
import collections
import os
import time
from collections import deque

import numpy as np
import torch
import torch.optim as optim
from torch import nn
from torch.utils.tensorboard import SummaryWriter

try:
    import gymnasium as gym
except ImportError:  # pragma: no cover
    import gym  # type: ignore

from tron_zoo.rl.args import add_env_args, add_experiment_args
from tron_zoo.rl.checkpointing import save_checkpoint
from tron_zoo.rl.env_config import from_args as env_config_from_args
from tron_zoo.rl.envs import build_vec_env
from tron_zoo.rl.models import NoisyDuelingDistributionalNetwork
from tron_zoo.rl.utils import build_run_name, set_seed


def finalize_args(args: argparse.Namespace) -> argparse.Namespace:
    if getattr(args, "single_player", False):
        args.num_agents = 1
    if args.num_envs % args.num_agents != 0:
        raise ValueError("--num-envs must be divisible by --num-agents.")
    if args.batch_size > args.buffer_size:
        raise ValueError("--batch-size must be <= --buffer-size.")
    return args


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    # fmt: off
    parser = argparse.ArgumentParser()
    add_experiment_args(parser, os.path.basename(__file__).rstrip(".py"))
    add_env_args(parser)

    # Algorithm specific arguments
    parser.add_argument("--total-timesteps", type=int, default=5_000_000,
                        help="total timesteps of the experiments")
    parser.add_argument("--learning-rate", type=float, default=6.25e-4,
                        help="the learning rate of the optimizer")
    parser.add_argument("--adam-eps", type=float, default=1.5e-4,
                        help="Adam epsilon")
    parser.add_argument("--num-envs", type=int, default=16,
                        help="the number of parallel agent environments")
    parser.add_argument("--buffer-size", type=int, default=100_000,
                        help="the replay memory buffer size")
    parser.add_argument("--gamma", type=float, default=0.99,
                        help="the discount factor gamma")
    parser.add_argument("--tau", type=float, default=1.0,
                        help="the target network update rate")
    parser.add_argument("--target-network-frequency", type=int, default=8_000,
                        help="global timesteps between target network updates")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="the batch size of sample from the reply memory")
    parser.add_argument("--learning-starts", type=int, default=20_000,
                        help="timestep to start learning")
    parser.add_argument("--train-frequency", type=int, default=4,
                        help="global timesteps between training updates")
    parser.add_argument("--n-step", type=int, default=3,
                        help="the number of steps to look ahead for n-step Q learning")
    parser.add_argument("--prioritized-replay-alpha", type=float, default=0.5,
                        help="alpha parameter for prioritized replay buffer")
    parser.add_argument("--prioritized-replay-beta", type=float, default=0.4,
                        help="beta parameter for prioritized replay buffer")
    parser.add_argument("--prioritized-replay-eps", type=float, default=1e-6,
                        help="epsilon parameter for prioritized replay buffer")
    parser.add_argument("--n-atoms", type=int, default=51,
                        help="the number of atoms")
    parser.add_argument("--v-min", type=float, default=-10.0,
                        help="the return lower bound")
    parser.add_argument("--v-max", type=float, default=10.0,
                        help="the return upper bound")
    parser.add_argument("--log-interval", type=int, default=1_000,
                        help="global timesteps between logging updates")
    parser.add_argument("--max-grad-norm", type=float, default=10.0,
                        help="the maximum norm for the gradient clipping")
    parser.add_argument("--epsilon-start", type=float, default=0.0,
                        help="starting epsilon for exploration")
    parser.add_argument("--epsilon-end", type=float, default=0.0,
                        help="final epsilon for exploration")
    parser.add_argument("--epsilon-fraction", type=float, default=0.1,
                        help="fraction of total timesteps for epsilon decay")
    parser.add_argument("--save-interval", type=int, default=50,
                        help="save a checkpoint every N updates (0 disables saving)")
    parser.add_argument("--checkpoint-dir", type=str, default=None,
                        help="directory to save checkpoints (defaults to runs/<run_name>/checkpoints)")
    # fmt: on

    args = parser.parse_args(argv)
    return finalize_args(args)


PrioritizedBatch = collections.namedtuple(
    "PrioritizedBatch", ["observations", "actions", "rewards", "next_observations", "dones", "indices", "weights"]
)


class SumSegmentTree:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.tree_size = 2 * capacity - 1
        self.tree = np.zeros(self.tree_size, dtype=np.float32)

    def _propagate(self, idx: int) -> None:
        parent = (idx - 1) // 2
        while parent >= 0:
            self.tree[parent] = self.tree[parent * 2 + 1] + self.tree[parent * 2 + 2]
            parent = (parent - 1) // 2

    def update(self, idx: int, value: float) -> None:
        tree_idx = idx + self.capacity - 1
        self.tree[tree_idx] = value
        self._propagate(tree_idx)

    def total(self) -> float:
        return float(self.tree[0])

    def retrieve(self, value: float) -> int:
        idx = 0
        while idx * 2 + 1 < self.tree_size:
            left = idx * 2 + 1
            right = left + 1
            if value <= self.tree[left]:
                idx = left
            else:
                value -= self.tree[left]
                idx = right
        return idx - (self.capacity - 1)


class MinSegmentTree:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.tree_size = 2 * capacity - 1
        self.tree = np.full(self.tree_size, float("inf"), dtype=np.float32)

    def _propagate(self, idx: int) -> None:
        parent = (idx - 1) // 2
        while parent >= 0:
            self.tree[parent] = min(self.tree[parent * 2 + 1], self.tree[parent * 2 + 2])
            parent = (parent - 1) // 2

    def update(self, idx: int, value: float) -> None:
        tree_idx = idx + self.capacity - 1
        self.tree[tree_idx] = value
        self._propagate(tree_idx)

    def min(self) -> float:
        return float(self.tree[0])


class PrioritizedReplayBuffer:
    def __init__(
        self,
        capacity: int,
        obs_shape: tuple[int, ...],
        obs_dtype: np.dtype,
        device: torch.device,
        n_step: int,
        gamma: float,
        alpha: float = 0.6,
        beta: float = 0.4,
        eps: float = 1e-6,
        num_envs: int = 1,
    ) -> None:
        self.capacity = capacity
        self.device = device
        self.n_step = n_step
        self.gamma = gamma
        self.alpha = alpha
        self.beta = beta
        self.eps = eps
        self.obs_shape = obs_shape
        self.num_envs = num_envs

        self.buffer_obs = np.zeros((capacity,) + obs_shape, dtype=obs_dtype)
        self.buffer_next_obs = np.zeros((capacity,) + obs_shape, dtype=obs_dtype)
        self.buffer_actions = np.zeros(capacity, dtype=np.int64)
        self.buffer_rewards = np.zeros(capacity, dtype=np.float32)
        self.buffer_dones = np.zeros(capacity, dtype=np.bool_)

        self.pos = 0
        self.size = 0
        self.max_priority = 1.0

        self.sum_tree = SumSegmentTree(capacity)
        self.min_tree = MinSegmentTree(capacity)

        self.n_step_buffers = [deque(maxlen=n_step) for _ in range(num_envs)]

    def _get_n_step_info(self, buffer: deque) -> tuple[float, np.ndarray, bool]:
        reward = 0.0
        next_obs = buffer[-1][3]
        done = buffer[-1][4]
        for i in range(len(buffer)):
            reward += (self.gamma ** i) * buffer[i][2]
            if buffer[i][4]:
                next_obs = buffer[i][3]
                done = True
                break
        return reward, next_obs, done

    def _store(self, obs: np.ndarray, action: int, reward: float, next_obs: np.ndarray, done: bool) -> None:
        idx = self.pos
        self.buffer_obs[idx] = obs
        self.buffer_next_obs[idx] = next_obs
        self.buffer_actions[idx] = action
        self.buffer_rewards[idx] = reward
        self.buffer_dones[idx] = done

        priority = self.max_priority ** self.alpha
        self.sum_tree.update(idx, priority)
        self.min_tree.update(idx, priority)

        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def add(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        dones: np.ndarray,
    ) -> None:
        obs_arr = np.asarray(obs)
        actions_arr = np.asarray(actions)
        rewards_arr = np.asarray(rewards, dtype=np.float32)
        next_obs_arr = np.asarray(next_obs)
        dones_arr = np.asarray(dones, dtype=np.bool_)

        if obs_arr.ndim == len(self.obs_shape):
            obs_arr = obs_arr[None, ...]
            actions_arr = actions_arr.reshape(1)
            rewards_arr = rewards_arr.reshape(1)
            next_obs_arr = next_obs_arr[None, ...]
            dones_arr = dones_arr.reshape(1)
        elif obs_arr.ndim != len(self.obs_shape) + 1:
            raise ValueError("Unexpected observation shape for replay buffer.")

        batch = obs_arr.shape[0]
        if batch != self.num_envs:
            raise ValueError("Replay buffer batch size does not match num_envs.")

        for idx in range(batch):
            buffer = self.n_step_buffers[idx]
            buffer.append(
                (
                    obs_arr[idx].copy(),
                    int(actions_arr[idx]),
                    float(rewards_arr[idx]),
                    next_obs_arr[idx].copy(),
                    bool(dones_arr[idx]),
                )
            )
            if len(buffer) < self.n_step:
                if dones_arr[idx]:
                    buffer.clear()
                continue
            reward, next_obs_n, done_n = self._get_n_step_info(buffer)
            obs0, action0 = buffer[0][0], int(buffer[0][1])
            self._store(obs0, action0, float(reward), next_obs_n, bool(done_n))
            if dones_arr[idx]:
                buffer.clear()

    def sample(self, batch_size: int) -> PrioritizedBatch:
        if self.size == 0:
            raise RuntimeError("Cannot sample from an empty buffer.")
        indices = []
        p_total = self.sum_tree.total() + 1e-8
        segment = p_total / batch_size
        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            upperbound = np.random.uniform(a, b)
            idx = self.sum_tree.retrieve(upperbound)
            indices.append(idx)

        samples = {
            "observations": torch.from_numpy(self.buffer_obs[indices]).to(self.device),
            "actions": torch.from_numpy(self.buffer_actions[indices]).to(self.device).unsqueeze(1),
            "rewards": torch.from_numpy(self.buffer_rewards[indices]).to(self.device).unsqueeze(1),
            "next_observations": torch.from_numpy(self.buffer_next_obs[indices]).to(self.device),
            "dones": torch.from_numpy(self.buffer_dones[indices]).to(self.device).unsqueeze(1),
        }

        probs = np.array([self.sum_tree.tree[idx + self.capacity - 1] for idx in indices], dtype=np.float32)
        weights = (self.size * probs / p_total) ** -self.beta
        weights = weights / weights.max()
        samples["weights"] = torch.from_numpy(weights).to(self.device).unsqueeze(1)
        samples["indices"] = indices

        return PrioritizedBatch(**samples)

    def update_priorities(self, indices: list[int], priorities: np.ndarray) -> None:
        priorities = np.abs(priorities) + self.eps
        self.max_priority = max(self.max_priority, float(priorities.max()))

        for idx, priority in zip(indices, priorities):
            priority = float(priority) ** self.alpha
            self.sum_tree.update(idx, priority)
            self.min_tree.update(idx, priority)


def _resolve_final_observation(
    next_obs: np.ndarray,
    truncations: np.ndarray,
    infos: object,
) -> np.ndarray:
    if not np.any(truncations):
        return next_obs
    real_next_obs = next_obs.copy()
    if isinstance(infos, dict):
        final_obs = infos.get("final_observation")
        if final_obs is not None:
            for idx, trunc in enumerate(truncations):
                if trunc and final_obs[idx] is not None:
                    real_next_obs[idx] = final_obs[idx]
        return real_next_obs
    if isinstance(infos, (list, tuple)):
        for idx, trunc in enumerate(truncations):
            if trunc and infos[idx] and "final_observation" in infos[idx]:
                real_next_obs[idx] = infos[idx]["final_observation"]
    return real_next_obs


def _has_final_observation(infos: object) -> bool:
    if isinstance(infos, dict):
        return "final_observation" in infos
    if isinstance(infos, (list, tuple)):
        return any(info and "final_observation" in info for info in infos)
    return False


def _linear_schedule(start: float, end: float, duration: int, step: int) -> float:
    if duration <= 0:
        return end
    fraction = min(float(step) / float(duration), 1.0)
    return start + fraction * (end - start)


def _maybe_adjust_obs_scale(
    q_network: NoisyDuelingDistributionalNetwork,
    target_network: NoisyDuelingDistributionalNetwork,
    sample_obs: np.ndarray,
) -> None:
    encoder = q_network.encoder
    scale = getattr(encoder, "obs_scale", None)
    if scale is None:
        return
    sample_max = float(np.nanmax(sample_obs)) if sample_obs.size > 0 else 0.0
    scale_max = float(scale.max().item())
    if sample_max <= 1.0 < scale_max:
        scale.fill_(1.0)
        target_network.encoder.obs_scale.fill_(1.0)
        print("Warning: obs appears normalized but obs_scale > 1.0; disabling rescale.")
    elif sample_max > 1.0 and scale_max <= 1.0:
        print("Warning: obs appears unnormalized but obs_scale <= 1.0; check env dtype/scale.")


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

    q_network = NoisyDuelingDistributionalNetwork(
        envs.single_observation_space,
        envs.single_action_space,
        args.n_atoms,
        args.v_min,
        args.v_max,
    ).to(device)
    optimizer = optim.Adam(q_network.parameters(), lr=args.learning_rate, eps=args.adam_eps)
    target_network = NoisyDuelingDistributionalNetwork(
        envs.single_observation_space,
        envs.single_action_space,
        args.n_atoms,
        args.v_min,
        args.v_max,
    ).to(device)
    target_network.load_state_dict(q_network.state_dict())

    obs_shape = envs.single_observation_space.shape
    assert obs_shape is not None, "Observation space must have a defined shape."
    rb = PrioritizedReplayBuffer(
        args.buffer_size,
        obs_shape,
        np.dtype(envs.single_observation_space.dtype),
        device,
        args.n_step,
        args.gamma,
        args.prioritized_replay_alpha,
        args.prioritized_replay_beta,
        args.prioritized_replay_eps,
        num_envs=args.num_envs,
    )

    if args.seed is not None:
        seeds = [args.seed + idx for idx in range(args.num_envs)]
        try:
            obs, _ = envs.reset(seed=seeds)
        except TypeError:
            obs, _ = envs.reset(seed=args.seed)
    else:
        obs, _ = envs.reset()
    episode_returns = np.zeros(args.num_envs, dtype=np.float32)
    episode_lengths = np.zeros(args.num_envs, dtype=np.int32)
    recent_lengths: deque[float] = deque(maxlen=100)
    global_step = 0
    start_time = time.time()
    update_idx = 0
    env_step = 0
    epsilon_duration = int(args.total_timesteps * args.epsilon_fraction)
    _maybe_adjust_obs_scale(q_network, target_network, np.asarray(obs))
    target_update_every = max(1, int(args.target_network_frequency // max(1, args.num_envs)))
    train_frequency = max(1, int(args.train_frequency))
    next_train_step = ((args.learning_starts // train_frequency) + 1) * train_frequency
    log_interval = int(args.log_interval)
    next_log_step = log_interval if log_interval > 0 else None
    report_every = report_interval if report_interval is not None else log_interval
    next_report_step = report_every if report_every and report_every > 0 else None

    while global_step < args.total_timesteps:
        rb.beta = min(
            1.0,
            args.prioritized_replay_beta
            + global_step * (1.0 - args.prioritized_replay_beta) / args.total_timesteps,
        )
        epsilon = _linear_schedule(args.epsilon_start, args.epsilon_end, epsilon_duration, global_step)

        with torch.no_grad():
            q_dist = q_network(torch.as_tensor(obs, device=device))
            q_values = torch.sum(q_dist * q_network.support, dim=2)
            greedy_actions = torch.argmax(q_values, dim=1).cpu().numpy()

        if epsilon > 0.0:
            random_actions = np.random.randint(0, envs.single_action_space.n, size=args.num_envs)
            explore_mask = np.random.random(size=args.num_envs) < epsilon
            actions = np.where(explore_mask, random_actions, greedy_actions)
        else:
            actions = greedy_actions

        next_obs, rewards, terminations, truncations, infos = envs.step(actions)
        env_step += 1
        done = np.logical_or(terminations, truncations)
        rewards = np.asarray(rewards, dtype=np.float32)

        episode_returns += rewards
        episode_lengths += 1
        for idx, is_done in enumerate(done):
            if is_done:
                player_idx = idx % args.num_agents
                writer.add_scalar(
                    f"charts/episodic_return-player{player_idx}",
                    episode_returns[idx],
                    global_step,
                )
                writer.add_scalar(
                    f"charts/episodic_length-player{player_idx}",
                    episode_lengths[idx],
                    global_step,
                )
                recent_lengths.append(float(episode_lengths[idx]))
                episode_returns[idx] = 0.0
                episode_lengths[idx] = 0

        real_next_obs = _resolve_final_observation(next_obs, truncations, infos)
        rb.add(obs, actions, rewards, real_next_obs, done)
        obs = next_obs

        global_step += args.num_envs

        if global_step > args.learning_starts and global_step >= next_train_step:
            q_network.reset_noise()
            target_network.reset_noise()
            data = rb.sample(args.batch_size)

            with torch.no_grad():
                next_dist = target_network(data.next_observations)
                support = target_network.support.view(1, -1)
                next_dist_online = q_network(data.next_observations)
                next_q_online = torch.sum(next_dist_online * support, dim=2)
                best_actions = torch.argmax(next_q_online, dim=1)
                next_pmfs = next_dist[torch.arange(args.batch_size), best_actions]

                gamma_n = args.gamma ** args.n_step
                next_atoms = data.rewards + gamma_n * support * (1 - data.dones.float())
                tz = next_atoms.clamp(args.v_min, args.v_max)

                delta_z = q_network.delta_z
                b = (tz - q_network.v_min) / delta_z
                l = b.floor().clamp(0, args.n_atoms - 1)
                u = b.ceil().clamp(0, args.n_atoms - 1)

                d_m_l = (u.float() + (l == b).float() - b) * next_pmfs
                d_m_u = (b - l) * next_pmfs

                target_pmfs = torch.zeros_like(next_pmfs)
                for i in range(target_pmfs.size(0)):
                    target_pmfs[i].index_add_(0, l[i].long(), d_m_l[i])
                    target_pmfs[i].index_add_(0, u[i].long(), d_m_u[i])

            dist = q_network(data.observations)
            pred_dist = dist.gather(1, data.actions.unsqueeze(-1).expand(-1, -1, args.n_atoms)).squeeze(1)
            log_pred = torch.log(pred_dist.clamp(min=1e-5, max=1 - 1e-5))

            loss_per_sample = -(target_pmfs * log_pred).sum(dim=1)
            loss = (loss_per_sample * data.weights.squeeze()).mean()

            new_priorities = loss_per_sample.detach().cpu().numpy()
            rb.update_priorities(data.indices, new_priorities)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q_network.parameters(), args.max_grad_norm)
            optimizer.step()
            update_idx += 1
            next_train_step += train_frequency

            if next_log_step is not None and global_step >= next_log_step:
                writer.add_scalar("losses/td_loss", loss.item(), global_step)
                q_values = (pred_dist * q_network.support).sum(dim=1)
                writer.add_scalar("losses/q_values", q_values.mean().item(), global_step)
                sps = int(global_step / (time.time() - start_time))
                writer.add_scalar("charts/SPS", sps, global_step)
                writer.add_scalar("charts/beta", rb.beta, global_step)
                writer.add_scalar("charts/epsilon", epsilon, global_step)
                next_log_step += log_interval

            if args.save_interval > 0 and update_idx % args.save_interval == 0:
                step_path = os.path.join(checkpoint_dir, f"ckpt_{global_step}.pt")
                latest_path = os.path.join(checkpoint_dir, "latest.pt")
                save_checkpoint(step_path, q_network, optimizer, args, config_payload, global_step, run_name)
                save_checkpoint(latest_path, q_network, optimizer, args, config_payload, global_step, run_name)

        if env_step % target_update_every == 0:
            for target_param, param in zip(target_network.parameters(), q_network.parameters()):
                target_param.data.copy_(args.tau * param.data + (1.0 - args.tau) * target_param.data)

        if next_report_step is not None and global_step >= next_report_step and recent_lengths and trial is not None:
            score = float(np.mean(recent_lengths))
            trial.report(score, global_step)
            if trial.should_prune():
                pruned = True
                break
            next_report_step += report_every

    envs.close()
    if args.save_interval > 0 and not pruned:
        final_path = os.path.join(checkpoint_dir, "final.pt")
        save_checkpoint(final_path, q_network, optimizer, args, config_payload, global_step, run_name)
    writer.close()

    if pruned:
        raise optuna.TrialPruned()

    return float(np.mean(recent_lengths)) if recent_lengths else -1e9


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
