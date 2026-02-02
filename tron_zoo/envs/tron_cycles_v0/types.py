from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Action(Enum):
    KEEP = 0
    TURN_LEFT = 1
    TURN_RIGHT = 2


class Direction(Enum):
    UP = (0, -1)
    RIGHT = (1, 0)
    DOWN = (0, 1)
    LEFT = (-1, 0)

    @property
    def delta(self) -> tuple[int, int]:
        return self.value

    def turn_left(self) -> "Direction":
        order = [Direction.UP, Direction.LEFT, Direction.DOWN, Direction.RIGHT]
        return order[(order.index(self) + 1) % 4]

    def turn_right(self) -> "Direction":
        order = [Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT]
        return order[(order.index(self) + 1) % 4]

    def apply(self, action: Action) -> "Direction":
        if action == Action.TURN_LEFT:
            return self.turn_left()
        if action == Action.TURN_RIGHT:
            return self.turn_right()
        return self


@dataclass
class AgentState:
    position: tuple[int, int]
    direction: Direction
    alive: bool = True


@dataclass
class WorldState:
    grid: "object"
    agents: list[AgentState]
    step_count: int
    max_steps: int
    width: int
    height: int
