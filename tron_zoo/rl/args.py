from __future__ import annotations

import argparse
from distutils.util import strtobool


def add_experiment_args(parser: argparse.ArgumentParser, exp_name_default: str) -> None:
    parser.add_argument(
        "--exp-name",
        type=str,
        default=exp_name_default,
        help="the name of this experiment",
    )
    parser.add_argument("--seed", type=int, default=1, help="seed of the experiment")
    parser.add_argument(
        "--torch-deterministic",
        type=lambda x: bool(strtobool(x)),
        default=True,
        nargs="?",
        const=True,
        help="if toggled, torch.backends.cudnn.deterministic=True",
    )
    parser.add_argument(
        "--cuda",
        type=lambda x: bool(strtobool(x)),
        default=True,
        nargs="?",
        const=True,
        help="if toggled, cuda will be enabled by default",
    )
    parser.add_argument(
        "--capture-video",
        type=lambda x: bool(strtobool(x)),
        default=False,
        nargs="?",
        const=True,
        help="whether to capture videos of the agent performances",
    )


def add_env_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--width", type=int, default=15, help="grid width")
    parser.add_argument("--height", type=int, default=15, help="grid height")
    parser.add_argument("--num-agents", type=int, default=2, help="number of agents per env")
    parser.add_argument("--max-steps", type=int, default=200, help="max steps per episode")
    parser.add_argument("--frame-stack", type=int, default=1, help="number of frames to stack")
    parser.add_argument(
        "--local-obs",
        type=lambda x: bool(strtobool(x)),
        default=False,
        nargs="?",
        const=True,
        help="use centered, direction-aligned observations",
    )
    parser.add_argument("--local-obs-range", type=int, default=40,
                        help="range in observation pixels for local-obs mode")
    parser.add_argument(
        "--single-player",
        type=lambda x: bool(strtobool(x)),
        default=False,
        nargs="?",
        const=True,
        help="enable single-player mode (forces num-agents=1)",
    )
    parser.add_argument("--survival-reward", type=float, default=0.01,
                        help="reward added each step if at least one agent is alive")


def add_env_override_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--width", type=int, default=None, help="override width from checkpoint")
    parser.add_argument("--height", type=int, default=None, help="override height from checkpoint")
    parser.add_argument("--num-agents", type=int, default=None, help="override num agents from checkpoint")
    parser.add_argument("--max-steps", type=int, default=None, help="override max steps from checkpoint")
    parser.add_argument("--frame-stack", type=int, default=None, help="override frame stack from checkpoint")
    parser.add_argument(
        "--local-obs",
        type=lambda x: bool(strtobool(x)),
        default=None,
        nargs="?",
        const=True,
        help="override centered observation mode",
    )
    parser.add_argument("--local-obs-range", type=int, default=None,
                        help="override local-obs range in observation pixels")
    parser.add_argument(
        "--single-player",
        type=lambda x: bool(strtobool(x)),
        default=None,
        nargs="?",
        const=True,
        help="override single-player mode",
    )
    parser.add_argument("--survival-reward", type=float, default=None,
                        help="override survival reward from checkpoint")
