from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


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

    def is_opposite(self, other: "Direction") -> bool:
        dx, dy = self.delta
        ox, oy = other.delta
        return dx == -ox and dy == -oy

    def apply(self, action: "Action") -> "Direction":
        desired = action.to_direction()
        if self.is_opposite(desired):
            return self
        return desired


class Action(Enum):
    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3

    def to_direction(self) -> Direction:
        if self == Action.UP:
            return Direction.UP
        if self == Action.RIGHT:
            return Direction.RIGHT
        if self == Action.DOWN:
            return Direction.DOWN
        if self == Action.LEFT:
            return Direction.LEFT
        raise ValueError(f"Unknown action: {self}")

    @classmethod
    def from_direction(cls, direction: Direction) -> "Action":
        if direction == Direction.UP:
            return cls.UP
        if direction == Direction.RIGHT:
            return cls.RIGHT
        if direction == Direction.DOWN:
            return cls.DOWN
        if direction == Direction.LEFT:
            return cls.LEFT
        raise ValueError(f"Unknown direction: {direction}")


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
