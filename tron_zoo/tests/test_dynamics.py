from __future__ import annotations

from tron_zoo.envs.tron_cycles_v0.dynamics import initialize_world, is_terminal, step_world
from tron_zoo.envs.tron_cycles_v0.types import Action


def test_deterministic_reset() -> None:
    state_a = initialize_world(9, 9, 2, 50, seed=123)
    state_b = initialize_world(9, 9, 2, 50, seed=123)
    assert state_a.grid.tolist() == state_b.grid.tolist()
    assert [a.position for a in state_a.agents] == [a.position for a in state_b.agents]
    assert [a.direction for a in state_a.agents] == [a.direction for a in state_b.agents]


def test_episode_terminates() -> None:
    state = initialize_world(7, 7, 2, 10, seed=1)
    for _ in range(12):
        actions = {i: Action.from_direction(agent.direction) for i, agent in enumerate(state.agents)}
        state, _, done = step_world(state, actions)
        if done:
            break
    assert is_terminal(state)
