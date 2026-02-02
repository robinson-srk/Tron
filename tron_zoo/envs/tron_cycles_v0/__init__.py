"""Tron Cycles v0 environment package."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from tron_zoo.envs.tron_cycles_v0.env import TronCyclesEnv

__all__ = ["TronCyclesEnv"]


def __getattr__(name: str):
    if name == "TronCyclesEnv":
        return import_module("tron_zoo.envs.tron_cycles_v0.env").TronCyclesEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
