from __future__ import annotations

import random
from typing import Iterable

import numpy as np

from tron_zoo.envs.tron_cycles_v0.types import Action, AgentState, Direction, WorldState

EMPTY = 0
WALL = -1


def initialize_world(
    width: int,
    height: int,
    num_agents: int,
    max_steps: int,
    seed: int | None,
) -> WorldState:
    grid = np.zeros((height, width), dtype=np.int16)
    grid[0, :] = WALL
    grid[-1, :] = WALL
    grid[:, 0] = WALL
    grid[:, -1] = WALL

    rng = random.Random(seed)
    interior = [(x, y) for y in range(1, height - 1) for x in range(1, width - 1)]
    rng.shuffle(interior)
    if num_agents > len(interior):
        raise ValueError("Not enough free cells for the requested number of agents.")

    directions = [Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT]
    agents: list[AgentState] = []
    for idx in range(num_agents):
        pos = interior[idx]
        direction = rng.choice(directions)
        agents.append(AgentState(position=pos, direction=direction, alive=True))

    return WorldState(
        grid=grid,
        agents=agents,
        step_count=0,
        max_steps=max_steps,
        width=width,
        height=height,
    )


def _targets_for_actions(
    agents: Iterable[AgentState], actions: dict[int, Action]
) -> tuple[list[Direction], list[tuple[int, int]]]:
    new_dirs: list[Direction] = []
    targets: list[tuple[int, int]] = []
    for idx, agent in enumerate(agents):
        if not agent.alive:
            new_dirs.append(agent.direction)
            targets.append(agent.position)
            continue
        action = actions.get(idx)
        direction = agent.direction if action is None else agent.direction.apply(action)
        dx, dy = direction.delta
        x, y = agent.position
        new_dirs.append(direction)
        targets.append((x + dx, y + dy))
    return new_dirs, targets


def step_world(state: WorldState, actions: dict[int, Action]) -> tuple[WorldState, list[float], bool]:
    grid = state.grid.copy()
    agents = [AgentState(a.position, a.direction, a.alive) for a in state.agents]
    new_dirs, targets = _targets_for_actions(agents, actions)

    dead = [False] * len(agents)
    occupied = {agent.position for agent in agents if agent.alive}

    # Wall and trail collisions against the current grid (no new trails yet).
    for idx, agent in enumerate(agents):
        if not agent.alive:
            dead[idx] = True
            continue
        tx, ty = targets[idx]
        if grid[ty, tx] == WALL:
            dead[idx] = True
        elif grid[ty, tx] > 0:
            dead[idx] = True
        elif (tx, ty) in occupied and (tx, ty) != agent.position:
            dead[idx] = True

    # Head-on collisions.
    target_map: dict[tuple[int, int], list[int]] = {}
    for idx, agent in enumerate(agents):
        if agent.alive and not dead[idx]:
            target_map.setdefault(targets[idx], []).append(idx)
    for indices in target_map.values():
        if len(indices) > 1:
            for idx in indices:
                dead[idx] = True

    # Swap collisions.
    for i, agent in enumerate(agents):
        if not agent.alive or dead[i]:
            continue
        for j, other in enumerate(agents):
            if i >= j or not other.alive or dead[j]:
                continue
            if targets[i] == other.position and targets[j] == agent.position:
                dead[i] = True
                dead[j] = True

    # Apply movement and trails for survivors.
    for idx, agent in enumerate(agents):
        if not agent.alive:
            continue
        if dead[idx]:
            agent.alive = False
            continue
        # Leave trail where the agent was.
        x, y = agent.position
        grid[y, x] = idx + 1
        agent.position = targets[idx]
        agent.direction = new_dirs[idx]

    next_state = WorldState(
        grid=grid,
        agents=agents,
        step_count=state.step_count + 1,
        max_steps=state.max_steps,
        width=state.width,
        height=state.height,
    )

    done = is_terminal(next_state)
    rewards = [0.0 for _ in agents]
    if done:
        rewards = terminal_rewards(next_state)

    return next_state, rewards, done


def is_terminal(state: WorldState) -> bool:
    alive_count = sum(1 for agent in state.agents if agent.alive)
    if len(state.agents) == 1:
        if alive_count == 0:
            return True
    else:
        if alive_count <= 1:
            return True
    if state.step_count >= state.max_steps:
        return True
    return False


def terminal_rewards(state: WorldState) -> list[float]:
    if state.step_count >= state.max_steps:
        return [0.0 for _ in state.agents]
    alive_indices = [i for i, agent in enumerate(state.agents) if agent.alive]
    if len(state.agents) == 1:
        if len(alive_indices) == 1:
            return [1.0]
        return [-1.0]
    if len(alive_indices) == 1:
        winner = alive_indices[0]
        return [1.0 if i == winner else -1.0 for i in range(len(state.agents))]
    return [-1.0 for _ in state.agents]
