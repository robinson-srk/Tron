# Tron Cycles – Game Rules (Authoritative)

This document defines the rules of the Tron Cycles game.
It is the single source of truth for gameplay behavior.

If the implementation disagrees with this document,
the implementation is incorrect.

---

## 1. World

- The game world is a discrete 2D grid.
- The grid has fixed width and height.
- The outer boundary of the grid consists of solid walls.
- Each cell is in exactly one of the following states:
  - EMPTY
  - WALL
  - TRAIL belonging to a specific player

---

## 2. Agents

Each agent has:
- a position (x, y) on the grid
- a facing direction: UP, RIGHT, DOWN, or LEFT
- an alive/dead state

Dead agents:
- do not move
- do not choose actions
- do not create trails

---

## 3. Actions

Each alive agent chooses exactly one action per game tick.

Action set:
- KEEP: continue moving in the current direction
- TURN_LEFT: rotate direction 90° left
- TURN_RIGHT: rotate direction 90° right

Rules:
- Direction changes are applied before movement.
- 180° turns (reverse direction) are not allowed.

---

## 4. Movement and Ticks

The game advances in discrete ticks.

During each tick:
1. Actions are collected from all alive agents.
2. Agent directions are updated.
3. Each agent computes its target cell (one step forward).
4. Collisions are resolved simultaneously.
5. The world state is updated.
6. The global step counter is incremented.

All agents move simultaneously.

---

## 5. Trails

- When an agent moves, the cell it leaves becomes a trail.
- Trails are permanent and never disappear.
- Trails are solid obstacles.

---

## 6. Collisions and Death

An agent dies if any of the following occurs:

### 6.1 Wall Collision
- The agent’s target cell is a wall.

### 6.2 Trail Collision
- The agent’s target cell contains any trail.

### 6.3 Head-on Collision
- Two or more agents move into the same target cell in the same tick.
- All involved agents die.

### 6.4 Swap Collision
- Agent A moves into agent B’s current cell
- Agent B moves into agent A’s current cell
- Both agents die

All collision resolution is simultaneous.

---

## 7. Episode Termination

An episode ends when:
- Exactly one agent remains alive (win condition)
- No agents remain alive (draw)
- The maximum number of steps is reached (draw)

Once the episode ends:
- No further movement occurs.
- The final state is terminal.

---

## 8. Rewards

Default reward scheme (win/lose):

- Winner: +1
- Losers: -1
- Draw: 0 for all agents

Rewards are assigned at episode termination.

---

## 9. Determinism

- Initial agent spawn positions must not overlap.
- With the same seed and same action sequence, the game must evolve identically.
- All randomness must be explicitly controlled.

---

## 10. Invariants

The following invariants must always hold:

- An agent never moves more than one cell per tick.
- An agent cannot survive a collision.
- Trails are never removed.
- Episodes always terminate.
- Game rules do not depend on rendering or input method.

---

## 11. Rule Priority

If any behavior is unclear:
- Prefer deterministic behavior.
- Prefer guaranteed termination.
- Prefer simpler and more testable rules.

This document has final authority over gameplay behavior.
