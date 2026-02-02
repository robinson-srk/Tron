from __future__ import annotations

from dataclasses import dataclass

try:
    import pygame
except ImportError as exc:  # pragma: no cover
    raise ImportError("pygame is required for keyboard input") from exc

from tron_zoo.envs.tron_cycles_v0.types import Action, Direction


@dataclass
class KeyboardController:
    keep_key: int = pygame.K_UP
    left_key: int = pygame.K_LEFT
    right_key: int = pygame.K_RIGHT

    def poll(self) -> Action:
        keys = pygame.key.get_pressed()
        if keys[self.left_key]:
            return Action.TURN_LEFT
        if keys[self.right_key]:
            return Action.TURN_RIGHT
        return Action.KEEP


@dataclass
class AbsoluteKeyboardController:
    up_key: int = pygame.K_UP
    down_key: int = pygame.K_DOWN
    left_key: int = pygame.K_LEFT
    right_key: int = pygame.K_RIGHT

    def desired_direction(self) -> Direction | None:
        keys = pygame.key.get_pressed()
        if keys[self.up_key]:
            return Direction.UP
        if keys[self.down_key]:
            return Direction.DOWN
        if keys[self.left_key]:
            return Direction.LEFT
        if keys[self.right_key]:
            return Direction.RIGHT
        return None

    def action_for(self, current_direction: Direction) -> Action:
        desired = self.desired_direction()
        if desired is None or desired == current_direction:
            return Action.KEEP
        if desired == current_direction.turn_left():
            return Action.TURN_LEFT
        if desired == current_direction.turn_right():
            return Action.TURN_RIGHT
        # Opposite direction is not allowed in Tron rules.
        return Action.KEEP
