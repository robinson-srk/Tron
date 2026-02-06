from __future__ import annotations

try:
    import gymnasium as gym
except ImportError:  # pragma: no cover
    import gym  # type: ignore

import numpy as np

from tron_zoo.envs.tron_cycles_v0.types import Action


def action_space() -> gym.spaces.Discrete:
    return gym.spaces.Discrete(len(Action))


def observation_space(
    width: int,
    height: int,
    local_obs: bool = False,
    local_obs_range: int = 40,
) -> gym.spaces.Box:
    if local_obs:
        size = int(local_obs_range) * 2 + 1
        return gym.spaces.Box(
            low=0,
            high=255,
            shape=(size, size, 3),
            dtype=np.uint8,
        )
    return gym.spaces.Box(
        low=0,
        high=255,
        shape=(height, width, 3),
        dtype=np.uint8,
    )
