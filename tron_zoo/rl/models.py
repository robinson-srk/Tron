from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.categorical import Categorical

try:
    import gymnasium as gym
except ImportError:  # pragma: no cover
    import gym  # type: ignore


def layer_init(layer: nn.Module, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Module:
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def infer_obs_scale(space: gym.spaces.Space) -> torch.Tensor | None:
    if not isinstance(space, gym.spaces.Box):
        return None
    high = np.asarray(space.high)
    if high.ndim == 0:
        return torch.tensor(float(high), dtype=torch.float32)
    if high.ndim >= 3:
        channel_high = high.reshape(-1, high.shape[-1]).max(axis=0)
        return torch.tensor(channel_high, dtype=torch.float32)
    return torch.tensor(float(high.max()), dtype=torch.float32)


class TronCnnEncoder(nn.Module):
    def __init__(self, observation_space: gym.spaces.Space) -> None:
        super().__init__()
        obs_shape = observation_space.shape
        if obs_shape is None or len(obs_shape) != 3:
            raise ValueError("Expected observation space with shape (H, W, C).")
        in_channels = obs_shape[2]
        obs_scale = infer_obs_scale(observation_space)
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        if self.obs_scale is not None:
            scale = self.obs_scale
            if scale.numel() == 1:
                x = x / scale
            else:
                x = x / scale.view(1, 1, 1, -1)
        x = self.network(x.permute((0, 3, 1, 2)))
        return self.fc(x)


class ActorCritic(nn.Module):
    def __init__(self, observation_space: gym.spaces.Space, action_space: gym.spaces.Space) -> None:
        super().__init__()
        if not isinstance(action_space, gym.spaces.Discrete):
            raise ValueError("ActorCritic only supports discrete action spaces.")
        self.encoder = TronCnnEncoder(observation_space)
        self.actor = layer_init(nn.Linear(512, action_space.n), std=0.01)
        self.critic = layer_init(nn.Linear(512, 1), std=1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def get_action_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.actor(self.encode(x))

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(self.encode(x))

    def get_action_and_value(
        self, x: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.encode(x)
        logits = self.actor(hidden)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(hidden)

    def act(self, x: torch.Tensor, stochastic: bool = True) -> torch.Tensor:
        logits = self.get_action_logits(x)
        if stochastic:
            return Categorical(logits=logits).sample()
        return torch.argmax(logits, dim=1)


class QNetwork(nn.Module):
    def __init__(self, observation_space: gym.spaces.Space, action_space: gym.spaces.Space) -> None:
        super().__init__()
        if not isinstance(action_space, gym.spaces.Discrete):
            raise ValueError("QNetwork only supports discrete action spaces.")
        self.encoder = TronCnnEncoder(observation_space)
        self.head = layer_init(nn.Linear(512, action_space.n), std=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


class NoisyLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, std_init: float = 0.5) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.std_init = std_init

        self.weight_mu = nn.Parameter(torch.FloatTensor(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.FloatTensor(out_features, in_features))
        self.register_buffer("weight_epsilon", torch.FloatTensor(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.FloatTensor(out_features))
        self.bias_sigma = nn.Parameter(torch.FloatTensor(out_features))
        self.register_buffer("bias_epsilon", torch.FloatTensor(out_features))
        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self) -> None:
        mu_range = 1 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.std_init / math.sqrt(self.in_features))
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.std_init / math.sqrt(self.out_features))

    def reset_noise(self) -> None:
        self.weight_epsilon.normal_()
        self.bias_epsilon.normal_()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.training:
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        return F.linear(input, weight, bias)


class NoisyDuelingDistributionalNetwork(nn.Module):
    def __init__(
        self,
        observation_space: gym.spaces.Space,
        action_space: gym.spaces.Space,
        n_atoms: int,
        v_min: float,
        v_max: float,
    ) -> None:
        super().__init__()
        if not isinstance(action_space, gym.spaces.Discrete):
            raise ValueError("Rainbow only supports discrete action spaces.")
        self.n_atoms = n_atoms
        self.v_min = v_min
        self.v_max = v_max
        self.delta_z = (v_max - v_min) / (n_atoms - 1)
        self.n_actions = action_space.n
        self.register_buffer("support", torch.linspace(v_min, v_max, n_atoms))

        self.encoder = TronCnnEncoder(observation_space)
        self.value_head = nn.Sequential(
            NoisyLinear(512, 512),
            nn.ReLU(),
            NoisyLinear(512, n_atoms),
        )
        self.advantage_head = nn.Sequential(
            NoisyLinear(512, 512),
            nn.ReLU(),
            NoisyLinear(512, n_atoms * self.n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        value = self.value_head(h).view(-1, 1, self.n_atoms)
        advantage = self.advantage_head(h).view(-1, self.n_actions, self.n_atoms)
        q_atoms = value + advantage - advantage.mean(dim=1, keepdim=True)
        return F.softmax(q_atoms, dim=2)

    def reset_noise(self) -> None:
        for layer in self.value_head:
            if isinstance(layer, NoisyLinear):
                layer.reset_noise()
        for layer in self.advantage_head:
            if isinstance(layer, NoisyLinear):
                layer.reset_noise()


def load_actor_critic_state(agent: ActorCritic, state_dict: dict[str, torch.Tensor]) -> None:
    try:
        agent.load_state_dict(state_dict)
        return
    except RuntimeError:
        migrated = _migrate_actor_critic_state_dict(state_dict)
        agent.load_state_dict(migrated)


def _migrate_actor_critic_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if any(key.startswith("encoder.") for key in state_dict):
        return state_dict
    migrated: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if key == "obs_scale":
            new_key = "encoder.obs_scale"
        elif key.startswith("network."):
            new_key = "encoder.network." + key[len("network."):]
        elif key.startswith("fc."):
            new_key = "encoder.fc." + key[len("fc."):]
        else:
            new_key = key
        migrated[new_key] = value
    return migrated
