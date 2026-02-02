from __future__ import annotations

import numpy as np

from tron_zoo.envs.tron_cycles_v0.dynamics import is_terminal, step_world
from tron_zoo.envs.tron_cycles_v0.types import Action, AgentState, Direction, WorldState


def make_state(
    width: int,
    height: int,
    agents: list[AgentState],
    trails: list[tuple[int, int, int]] | None = None,
    max_steps: int = 50,
    step_count: int = 0,
) -> WorldState:
    grid = np.zeros((height, width), dtype=np.int16)
    grid[0, :] = -1
    grid[-1, :] = -1
    grid[:, 0] = -1
    grid[:, -1] = -1
    if trails:
        for x, y, owner_idx in trails:
            grid[y, x] = owner_idx + 1
    return WorldState(
        grid=grid,
        agents=agents,
        step_count=step_count,
        max_steps=max_steps,
        width=width,
        height=height,
    )


def test_wall_collision_kills_agent_only() -> None:
    agents = [
        AgentState((1, 1), Direction.LEFT, True),
        AgentState((3, 1), Direction.RIGHT, True),
        AgentState((1, 3), Direction.DOWN, True),
    ]
    state = make_state(7, 7, agents)
    next_state, _, done = step_world(
        state, {0: Action.KEEP, 1: Action.KEEP, 2: Action.KEEP}
    )

    assert next_state.agents[0].alive is False
    assert next_state.agents[1].alive is True
    assert next_state.agents[2].alive is True
    assert done is False


def test_trail_collision_kills_agent() -> None:
    agents = [
        AgentState((2, 2), Direction.RIGHT, True),
        AgentState((4, 4), Direction.UP, True),
        AgentState((4, 2), Direction.UP, True),
    ]
    # Place a trail in front of agent 0.
    trails = [(3, 2, 1)]
    state = make_state(7, 7, agents, trails=trails)
    next_state, _, done = step_world(state, {0: Action.KEEP, 1: Action.KEEP, 2: Action.KEEP})

    assert next_state.agents[0].alive is False
    assert next_state.agents[1].alive is True
    assert next_state.agents[2].alive is True
    assert done is False


def test_head_on_collision_kills_both() -> None:
    agents = [
        AgentState((2, 2), Direction.RIGHT, True),
        AgentState((4, 2), Direction.LEFT, True),
    ]
    state = make_state(7, 7, agents)
    next_state, _, done = step_world(state, {0: Action.KEEP, 1: Action.KEEP})

    assert next_state.agents[0].alive is False
    assert next_state.agents[1].alive is False
    assert done is True


def test_swap_collision_kills_both() -> None:
    agents = [
        AgentState((2, 2), Direction.RIGHT, True),
        AgentState((3, 2), Direction.LEFT, True),
    ]
    state = make_state(7, 7, agents)
    next_state, _, done = step_world(state, {0: Action.KEEP, 1: Action.KEEP})

    assert next_state.agents[0].alive is False
    assert next_state.agents[1].alive is False
    assert done is True


def test_trail_is_left_on_move() -> None:
    agents = [
        AgentState((2, 2), Direction.RIGHT, True),
        AgentState((4, 4), Direction.UP, True),
    ]
    state = make_state(7, 7, agents)
    next_state, _, _ = step_world(state, {0: Action.KEEP, 1: Action.KEEP})

    assert next_state.grid[2, 2] == 1
    assert next_state.grid[4, 4] == 2
    # New head positions are not stored in the grid.
    assert next_state.grid[2, 3] == 0
    assert next_state.grid[3, 4] == 0


def test_dead_agent_does_not_move_or_leave_trail() -> None:
    agents = [
        AgentState((2, 2), Direction.RIGHT, False),
        AgentState((4, 4), Direction.UP, True),
    ]
    state = make_state(7, 7, agents)
    next_state, _, _ = step_world(state, {0: Action.KEEP, 1: Action.KEEP})

    assert next_state.agents[0].position == (2, 2)
    assert next_state.grid[2, 2] == 0


def test_direction_updates_before_movement() -> None:
    agents = [AgentState((2, 2), Direction.UP, True), AgentState((4, 4), Direction.UP, True)]
    state = make_state(7, 7, agents)
    next_state, _, _ = step_world(state, {0: Action.TURN_RIGHT, 1: Action.KEEP})

    assert next_state.agents[0].direction == Direction.RIGHT
    assert next_state.agents[0].position == (3, 2)


def test_step_counter_increments() -> None:
    agents = [AgentState((2, 2), Direction.RIGHT, True), AgentState((4, 4), Direction.UP, True)]
    state = make_state(7, 7, agents, step_count=5)
    next_state, _, _ = step_world(state, {0: Action.KEEP, 1: Action.KEEP})

    assert next_state.step_count == 6


def test_max_steps_causes_termination() -> None:
    agents = [AgentState((2, 2), Direction.RIGHT, True), AgentState((4, 4), Direction.UP, True)]
    state = make_state(7, 7, agents, max_steps=1, step_count=0)
    next_state, _, done = step_world(state, {0: Action.KEEP, 1: Action.KEEP})

    assert next_state.step_count == 1
    assert done is True
    assert is_terminal(next_state) is True
