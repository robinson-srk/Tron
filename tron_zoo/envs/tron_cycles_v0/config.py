from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TronConfig:
    width: int = 15
    height: int = 15
    num_agents: int = 2
    max_steps: int = 500
    seed: int | None = None
    render_mode: str | None = None  # None, "rgb_array", "human"
    ego_centric_obs: bool = True
    local_obs: bool = False
    local_obs_range: int = 40
    fps: int = 15
    cell_size: int = 24
    survival_reward: float = 0.0
    single_player: bool = False

    def __post_init__(self) -> None:
        if self.width < 5 or self.height < 5:
            raise ValueError("Grid is too small for Tron.")
        if not self.single_player and self.num_agents < 2:
            raise ValueError("At least two agents are required unless single_player is enabled.")
        if self.single_player and self.num_agents != 1:
            raise ValueError("single_player requires num_agents=1.")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive.")
        if self.render_mode not in (None, "rgb_array", "human"):
            raise ValueError("render_mode must be None, 'rgb_array', or 'human'.")
        if self.local_obs_range <= 0:
            raise ValueError("local_obs_range must be positive.")
