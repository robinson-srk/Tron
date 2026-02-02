from __future__ import annotations

from tron_zoo.envs.tron_cycles_v0.dynamics import terminal_rewards
from tron_zoo.envs.tron_cycles_v0.types import WorldState


def rewards_for_state(state: WorldState) -> list[float]:
    return terminal_rewards(state)
