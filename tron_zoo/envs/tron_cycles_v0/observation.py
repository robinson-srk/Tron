from __future__ import annotations

import numpy as np

from tron_zoo.envs.tron_cycles_v0.types import WorldState


def state_to_rgb(state: WorldState, palette: list[tuple[int, int, int]]) -> np.ndarray:
    height, width = state.height, state.width
    image = np.zeros((height, width, 3), dtype=np.uint8)

    # Walls
    wall_color = (200, 200, 200)
    image[state.grid == -1] = wall_color

    # Trails
    for agent_idx in range(len(state.agents)):
        color = palette[agent_idx % len(palette)]
        image[state.grid == (agent_idx + 1)] = color

    # Agent heads
    for idx, agent in enumerate(state.agents):
        if not agent.alive:
            continue
        x, y = agent.position
        head_color = _brighten(palette[idx % len(palette)])
        image[y, x] = head_color

    return image


def state_to_rgb_ego(
    state: WorldState,
    self_index: int,
    self_color: tuple[int, int, int],
    opponent_color: tuple[int, int, int],
) -> np.ndarray:
    height, width = state.height, state.width
    image = np.zeros((height, width, 3), dtype=np.uint8)

    # Walls
    wall_color = (200, 200, 200)
    image[state.grid == -1] = wall_color

    # Trails
    for agent_idx in range(len(state.agents)):
        color = self_color if agent_idx == self_index else opponent_color
        image[state.grid == (agent_idx + 1)] = color

    # Agent heads
    for idx, agent in enumerate(state.agents):
        if not agent.alive:
            continue
        x, y = agent.position
        base = self_color if idx == self_index else opponent_color
        image[y, x] = _brighten(base)

    return image


def _brighten(color: tuple[int, int, int]) -> tuple[int, int, int]:
    return tuple(min(255, int(c + 80)) for c in color)
