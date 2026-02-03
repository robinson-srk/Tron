from __future__ import annotations

from dataclasses import dataclass

try:
    import pygame
except ImportError as exc:  # pragma: no cover
    raise ImportError("pygame is required for keyboard input") from exc

from tron_zoo.envs.tron_cycles_v0.types import Action, Direction


@dataclass
class KeyboardController:
    up_key: int = pygame.K_UP
    down_key: int = pygame.K_DOWN
    left_key: int = pygame.K_LEFT
    right_key: int = pygame.K_RIGHT
    last_action: Action = Action.UP

    def poll(self) -> Action:
        keys = pygame.key.get_pressed()
        if keys[self.up_key]:
            self.last_action = Action.UP
        elif keys[self.down_key]:
            self.last_action = Action.DOWN
        elif keys[self.left_key]:
            self.last_action = Action.LEFT
        elif keys[self.right_key]:
            self.last_action = Action.RIGHT
        return self.last_action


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
        if desired is None or desired == current_direction or current_direction.is_opposite(desired):
            return Action.from_direction(current_direction)
        return Action.from_direction(desired)
