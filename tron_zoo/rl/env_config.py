from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from tron_zoo.envs.tron_cycles_v0.config import TronConfig


@dataclass(frozen=True)
class EnvConfig:
    width: int
    height: int
    num_agents: int
    max_steps: int
    frame_stack: int
    ego_centric_obs: bool
    local_obs: bool
    local_obs_range: int
    survival_reward: float
    single_player: bool
    seed: int | None
    render_mode: str | None
    fps: int
    cell_size: int

    def to_tron_config(self) -> TronConfig:
        return TronConfig(
            width=self.width,
            height=self.height,
            num_agents=self.num_agents,
            max_steps=self.max_steps,
            seed=self.seed,
            render_mode=self.render_mode,
            fps=self.fps,
            cell_size=self.cell_size,
            ego_centric_obs=self.ego_centric_obs,
            local_obs=self.local_obs,
            local_obs_range=self.local_obs_range,
            survival_reward=self.survival_reward,
            single_player=self.single_player,
        )

    def to_payload(self) -> dict[str, object]:
        return {
            "width": self.width,
            "height": self.height,
            "num_agents": self.num_agents,
            "max_steps": self.max_steps,
            "seed": self.seed,
            "render_mode": self.render_mode,
            "ego_centric_obs": self.ego_centric_obs,
            "local_obs": self.local_obs,
            "local_obs_range": self.local_obs_range,
            "fps": self.fps,
            "cell_size": self.cell_size,
            "frame_stack": self.frame_stack,
            "survival_reward": self.survival_reward,
            "single_player": self.single_player,
        }


def from_args(args: Any, render_mode: str | None) -> EnvConfig:
    num_agents = int(args.num_agents)
    single_player = bool(getattr(args, "single_player", False) or num_agents == 1)
    if single_player:
        num_agents = 1
    return EnvConfig(
        width=int(args.width),
        height=int(args.height),
        num_agents=num_agents,
        max_steps=int(args.max_steps),
        frame_stack=int(args.frame_stack),
        ego_centric_obs=True,
        local_obs=bool(getattr(args, "local_obs", False)),
        local_obs_range=int(getattr(args, "local_obs_range", 40)),
        survival_reward=float(args.survival_reward),
        single_player=single_player,
        seed=None,
        render_mode=render_mode,
        fps=int(TronConfig.fps),
        cell_size=int(TronConfig.cell_size),
    )


def from_checkpoint(
    args: Any,
    checkpoint_config: Mapping[str, Any],
    checkpoint_args: Mapping[str, Any],
    render_mode: str | None,
    seed_override: int | None,
) -> EnvConfig:
    width = _get_value(args.width, checkpoint_config, checkpoint_args, "width", 15)
    height = _get_value(args.height, checkpoint_config, checkpoint_args, "height", 15)
    num_agents = _get_value(args.num_agents, checkpoint_config, checkpoint_args, "num_agents", 2)
    max_steps = _get_value(args.max_steps, checkpoint_config, checkpoint_args, "max_steps", 200)
    frame_stack = _get_value(args.frame_stack, checkpoint_config, checkpoint_args, "frame_stack", 1)
    local_obs = _get_flag(
        getattr(args, "local_obs", None),
        checkpoint_config,
        checkpoint_args,
        "local_obs",
        False,
    )
    local_obs_range = _get_value(
        getattr(args, "local_obs_range", None),
        checkpoint_config,
        checkpoint_args,
        "local_obs_range",
        40,
    )
    survival_reward = _get_float(
        args.survival_reward,
        checkpoint_config,
        checkpoint_args,
        "survival_reward",
        0.0,
    )
    single_player = _get_flag(
        getattr(args, "single_player", None),
        checkpoint_config,
        checkpoint_args,
        "single_player",
        False,
    )
    if single_player:
        num_agents = 1

    seed = seed_override if seed_override is not None else checkpoint_config.get("seed", None)
    fps = int(checkpoint_config.get("fps", TronConfig.fps))
    cell_size = int(checkpoint_config.get("cell_size", TronConfig.cell_size))

    return EnvConfig(
        width=width,
        height=height,
        num_agents=num_agents,
        max_steps=max_steps,
        frame_stack=frame_stack,
        ego_centric_obs=True,
        local_obs=local_obs,
        local_obs_range=local_obs_range,
        survival_reward=survival_reward,
        single_player=single_player,
        seed=seed,
        render_mode=render_mode,
        fps=fps,
        cell_size=cell_size,
    )


def _get_value(
    override: int | None,
    config: Mapping[str, Any],
    args: Mapping[str, Any],
    key: str,
    default: int,
) -> int:
    if override is not None:
        return int(override)
    if key in config:
        return int(config[key])
    if key in args:
        return int(args[key])
    return int(default)


def _get_flag(
    override: bool | None,
    config: Mapping[str, Any],
    args: Mapping[str, Any],
    key: str,
    default: bool,
) -> bool:
    if override is not None:
        return bool(override)
    if key in config:
        return bool(config[key])
    if key in args:
        return bool(args[key])
    return bool(default)


def _get_float(
    override: float | None,
    config: Mapping[str, Any],
    args: Mapping[str, Any],
    key: str,
    default: float,
) -> float:
    if override is not None:
        return float(override)
    if key in config:
        return float(config[key])
    if key in args:
        return float(args[key])
    return float(default)
