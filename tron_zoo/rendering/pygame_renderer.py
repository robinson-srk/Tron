from __future__ import annotations

from typing import Iterable

try:
    import pygame
except ImportError as exc:  # pragma: no cover
    raise ImportError("pygame is required for human rendering") from exc

from tron_zoo.envs.tron_cycles_v0.types import WorldState


class PygameRenderer:
    def __init__(self, width: int, height: int, cell_size: int, fps: int) -> None:
        self.width = width
        self.height = height
        self.cell_size = cell_size
        self.fps = fps
        self._clock = pygame.time.Clock()
        self._screen = pygame.display.set_mode(
            (self.width * self.cell_size, self.height * self.cell_size)
        )
        pygame.display.set_caption("Tron Cycles")

    def render(self, state: WorldState, palette: Iterable[tuple[int, int, int]]) -> None:
        self._handle_events()
        self._screen.fill((15, 15, 15))
        palette_list = list(palette)

        for y in range(state.height):
            for x in range(state.width):
                cell = state.grid[y, x]
                if cell == -1:
                    color = (200, 200, 200)
                elif cell > 0:
                    color = palette_list[(cell - 1) % len(palette_list)]
                else:
                    color = (20, 20, 20)
                self._draw_cell(x, y, color)

        for idx, agent in enumerate(state.agents):
            if not agent.alive:
                continue
            color = self._brighten(palette_list[idx % len(palette_list)])
            x, y = agent.position
            self._draw_cell(x, y, color)

        pygame.display.flip()
        self._clock.tick(self.fps)

    def close(self) -> None:
        pygame.display.quit()

    def _draw_cell(self, x: int, y: int, color: tuple[int, int, int]) -> None:
        rect = pygame.Rect(
            x * self.cell_size,
            y * self.cell_size,
            self.cell_size,
            self.cell_size,
        )
        pygame.draw.rect(self._screen, color, rect)

    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.display.quit()

    @staticmethod
    def _brighten(color: tuple[int, int, int]) -> tuple[int, int, int]:
        return tuple(min(255, int(c + 80)) for c in color)
