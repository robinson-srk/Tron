from __future__ import annotations

import glob
import os
import time
from dataclasses import dataclass
from typing import Any, Mapping

import torch


@dataclass(frozen=True)
class Checkpoint:
    agent_state_dict: dict[str, Any]
    optimizer_state_dict: dict[str, Any] | None
    args: Mapping[str, Any]
    config: Mapping[str, Any]
    global_step: int
    run_name: str
    timestamp: float


def save_checkpoint(
    path: str,
    agent: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    args: Any,
    config: Mapping[str, Any],
    global_step: int,
    run_name: str,
) -> None:
    if hasattr(args, "__dict__"):
        args_payload = vars(args)
    else:
        args_payload = dict(args)
    payload = {
        "agent_state_dict": agent.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "args": args_payload,
        "config": dict(config),
        "global_step": global_step,
        "run_name": run_name,
        "timestamp": time.time(),
    }
    tmp_path = f"{path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(path: str, device: torch.device) -> Checkpoint:
    payload = torch.load(path, map_location=device)
    return Checkpoint(
        agent_state_dict=payload["agent_state_dict"],
        optimizer_state_dict=payload.get("optimizer_state_dict"),
        args=payload.get("args", {}),
        config=payload.get("config", {}),
        global_step=int(payload.get("global_step", 0)),
        run_name=str(payload.get("run_name", "")),
        timestamp=float(payload.get("timestamp", 0.0)),
    )


def latest_checkpoint_in_dir(checkpoint_dir: str) -> str | None:
    latest_path = os.path.join(checkpoint_dir, "latest.pt")
    if os.path.isfile(latest_path):
        return latest_path

    candidates = []
    for path in glob.glob(os.path.join(checkpoint_dir, "*.pt")):
        if path.endswith(".tmp"):
            continue
        candidates.append(path)
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


def find_latest_checkpoint(checkpoint: str | None, checkpoint_dir: str | None) -> str | None:
    if checkpoint:
        return checkpoint if os.path.isfile(checkpoint) else None
    if checkpoint_dir:
        return latest_checkpoint_in_dir(checkpoint_dir)

    candidates = []
    for path in glob.glob(os.path.join("runs", "**", "checkpoints"), recursive=True):
        ckpt = latest_checkpoint_in_dir(path)
        if ckpt:
            candidates.append(ckpt)
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)
