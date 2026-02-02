# Tron Cycles – Project Specification

## 1. Purpose

The goal of this project is to implement a clean, modular, and deterministic
multi-agent Tron Cycles (Light Cycles) environment compatible with PettingZoo.

The environment must:
- Support adversarial multi-agent play (n agents, default = 2)
- Output Atari-like RGB observations
- Support visualization and human play
- Be designed as a true multi-agent environment
- Be implemented with clean, maintainable Python code

Code quality, clarity, and correctness are higher priority than feature richness.

---

## 2. Core Design Principles

The project must follow these principles:

1. Separation of concerns  
   - Game logic, environment interface, rendering, and human input must be separated.
2. Determinism  
   - Given the same seed and actions, the game must evolve identically.
3. Explicit state  
   - All game state must be explicit and inspectable.
4. Testability  
   - Core logic must be testable without rendering or PettingZoo.
5. Termination safety  
   - No episode may run forever.

---

## 3. High-Level Architecture

The project is structured into four conceptual layers:

1. Game Logic Layer  
   - Implements Tron rules and state transitions.
   - Pure logic, no rendering, no PettingZoo dependency.

2. Environment Layer  
   - Wraps the game logic into a PettingZoo AEC environment.
   - Handles action collection, observations, rewards, and termination flags.

3. Rendering Layer  
   - Responsible only for visualization.
   - Must not contain game rules.

4. Runner / Human Interface Layer  
   - Handles window lifetime, keyboard input, and control flow.
   - Decides what happens when an episode ends.

---

## 4. Repository Structure (Recommended)

tron_zoo/
├── envs/
│   └── tron_cycles_v0/
│       ├── env.py              # PettingZoo AEC coordination
│       ├── config.py           # configuration dataclass
│       ├── types.py            # enums and state dataclasses
│       ├── dynamics.py         # pure game logic
│       ├── observation.py      # state/grid → RGB
│       ├── rewards.py
│       └── spaces.py
├── rendering/
│   └── pygame_renderer.py
├── human/
│   └── keyboard_controller.py
├── scripts/
│   ├── play.py
│   └── smoke.py
├── tests/
│   └── unit and integration tests
└── README.md

This structure is a guideline, not a strict requirement,
but the separation of responsibilities is mandatory.

---

## 5. Configuration

All environment configuration must be centralized in a dataclass.

Example fields include:
- grid width and height
- number of agents
- maximum number of steps per episode
- random seed
- rendering mode (none, rgb_array, human)
- rendering parameters (fps, cell size)

The configuration object should be immutable once created.

---

## 6. Game State Representation

The game state must be explicit and structured.

Typical elements:
- A grid representing walls and trails
- A per-agent state containing:
  - position
  - direction
  - alive/dead flag
- A global step counter

State transitions must be predictable and reproducible.

---

## 7. Core Game Logic

The core game logic must be implemented as a pure function
(or a small set of pure functions) that:

- Takes the current world state and agent actions
- Applies one simultaneous game tick
- Resolves movement and collisions
- Updates trails and agent states
- Produces:
  - the next world state
  - per-agent rewards
  - termination and truncation signals

This logic must not depend on:
- PettingZoo
- pygame
- rendering
- global mutable state

---

## 8. PettingZoo Environment Integration

The environment must follow the PettingZoo AEC (Agent Environment Cycle) API.

Key requirements:
- Agents act in a fixed order, but game resolution is simultaneous.
- Actions are collected for all alive agents before resolving a tick.
- The environment must advance deterministically.
- Dead agents must not block the agent iteration.
- The episode must terminate when the game is over or max_steps is reached.

Agent naming convention:
- player_0, player_1, ..., player_(n-1)

---

## 9. Observations

Observations must be Atari-like RGB images:
- dtype: uint8
- shape: (height, width, 3)
- one pixel per grid cell

The observation represents the full game state:
- walls
- trails of all players
- current agent positions

All agents receive the same global observation.

---

## 10. Rendering and Visualization

Visualization is optional and must not affect game logic.

Key requirements:
- Rendering must reflect the current state accurately.
- Rendering code must not mutate the game state.
- The environment must not control the lifetime of the rendering window.

When rendering is enabled for humans:
- The UI loop must continue independently of episode termination.
- Episode end must transition to an end state, not close the program.

---

## 11. Human Play

The project must allow a human to control at least one agent using the keyboard.

Requirements:
- Human input maps cleanly to agent actions.
- Other agents may be controlled by simple policies (e.g. random).
- Human control must be optional and external to the environment.

---

## 12. Smoke Test and Validation

A minimal executable script must exist that:
- Creates the environment
- Resets it
- Runs a bounded number of steps with dummy actions
- Confirms that the episode terminates correctly

This script serves as a basic correctness check.

---

## 13. Definition of Done

The project is considered complete when:
- The environment runs without crashes
- Episodes always terminate
- Game rules are correctly enforced
- Rendering and human play work as expected
- Code is clean, modular, and readable
