from __future__ import annotations

try:
    import gymnasium as gym
except ImportError:  # pragma: no cover
    import gym  # type: ignore

import numpy as np

from tron_zoo.envs.tron_cycles_v0.types import Action


def action_space() -> gym.spaces.Discrete:
    return gym.spaces.Discrete(len(Action))


def observation_space(width: int, height: int) -> gym.spaces.Box:
    return gym.spaces.Box(
        low=0,
        high=255,
        shape=(height, width, 3),
        dtype=np.uint8,
    )
