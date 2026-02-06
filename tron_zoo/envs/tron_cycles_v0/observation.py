from __future__ import annotations

import numpy as np

from tron_zoo.envs.tron_cycles_v0.types import Direction, WorldState

INACCESSIBLE_COLOR = (80, 80, 80)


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


def state_to_rgb_ego_view(
    state: WorldState,
    self_index: int,
    self_color: tuple[int, int, int],
    opponent_color: tuple[int, int, int],
    view_range: int,
    inaccessible_color: tuple[int, int, int] = INACCESSIBLE_COLOR,
) -> np.ndarray:
    full = state_to_rgb_ego(state, self_index, self_color, opponent_color)
    agent = state.agents[self_index]
    view = _crop_centered(full, agent.position, view_range, inaccessible_color)
    # Rotate so the agent's direction always points up in the observation.
    rotation = _rotation_for_direction(agent.direction)
    if rotation:
        view = np.rot90(view, k=rotation)
    return view


def _brighten(color: tuple[int, int, int]) -> tuple[int, int, int]:
    return tuple(min(255, int(c + 80)) for c in color)


def _crop_centered(
    image: np.ndarray,
    center: tuple[int, int],
    view_range: int,
    fill_color: tuple[int, int, int],
) -> np.ndarray:
    view_range = int(view_range)
    size = view_range * 2 + 1
    output = np.empty((size, size, 3), dtype=np.uint8)
    output[:] = fill_color

    cx, cy = center
    x_min = cx - view_range
    y_min = cy - view_range
    x_max = cx + view_range
    y_max = cy + view_range

    src_x0 = max(0, x_min)
    src_y0 = max(0, y_min)
    src_x1 = min(image.shape[1] - 1, x_max)
    src_y1 = min(image.shape[0] - 1, y_max)

    if src_x0 <= src_x1 and src_y0 <= src_y1:
        dst_x0 = src_x0 - x_min
        dst_y0 = src_y0 - y_min
        dst_x1 = dst_x0 + (src_x1 - src_x0) + 1
        dst_y1 = dst_y0 + (src_y1 - src_y0) + 1
        output[dst_y0:dst_y1, dst_x0:dst_x1] = image[src_y0:src_y1 + 1, src_x0:src_x1 + 1]

    return output


def _rotation_for_direction(direction: Direction) -> int:
    if direction == Direction.UP:
        return 0
    if direction == Direction.RIGHT:
        return 1
    if direction == Direction.DOWN:
        return 2
    if direction == Direction.LEFT:
        return 3
    return 0
