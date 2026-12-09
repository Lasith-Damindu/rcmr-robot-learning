"""Discrete grid-world environment with a small gym-like API.

The agent lives on an N x N grid, starts at a fixed cell, and must reach a goal
cell while avoiding obstacle cells. Actions are the 4 cardinal moves.

Observation (float32 vector, dim = 4):
    [x / (N-1), y / (N-1), gx / (N-1), gy / (N-1)]

Reward:
    +1.0  on reaching the goal (episode ends, terminal)
    -1.0  on stepping into an obstacle (agent stays put, not terminal)
    -0.01 per step otherwise (encourages short paths)

Episode ends on reaching the goal or after `max_steps`.
"""

from __future__ import annotations

import numpy as np


# action -> (dx, dy)
ACTIONS = {
    0: (0, -1),  # up
    1: (0, 1),   # down
    2: (-1, 0),  # left
    3: (1, 0),   # right
}
ACTION_NAMES = {0: "up", 1: "down", 2: "left", 3: "right"}


class GridWorld:
    """A simple deterministic grid world."""

    n_actions = 4
    obs_dim = 4

    def __init__(
        self,
        size: int = 8,
        start=(0, 0),
        goal=None,
        obstacles=None,
        max_steps: int = 100,
        step_penalty: float = 0.01,
        obstacle_penalty: float = 1.0,
        goal_reward: float = 1.0,
        seed: int | None = None,
    ):
        self.size = int(size)
        self.start = tuple(start)
        self.goal = tuple(goal) if goal is not None else (self.size - 1, self.size - 1)
        self.max_steps = int(max_steps)
        self.step_penalty = float(step_penalty)
        self.obstacle_penalty = float(obstacle_penalty)
        self.goal_reward = float(goal_reward)
        self.rng = np.random.default_rng(seed)

        if obstacles is None:
            obstacles = self._default_obstacles()
        self.obstacles = set(tuple(o) for o in obstacles)
        # Make sure start/goal are never obstacles.
        self.obstacles.discard(self.start)
        self.obstacles.discard(self.goal)

        self._pos = self.start
        self._t = 0

    # Helpers
    def _default_obstacles(self):
        """A deterministic diagonal-ish wall with a gap, scaled to grid size."""
        obs = []
        mid = self.size // 2
        for y in range(self.size):
            if y == mid:  # leave a gap row
                continue
            obs.append((mid, y))
        return obs

    def _in_bounds(self, x, y):
        return 0 <= x < self.size and 0 <= y < self.size

    def _make_obs(self):
        x, y = self._pos
        gx, gy = self.goal
        d = max(self.size - 1, 1)
        return np.array([x / d, y / d, gx / d, gy / d], dtype=np.float32)

    # Gym API
    def reset(self, *, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._pos = self.start
        self._t = 0
        return self._make_obs()

    def step(self, action: int):
        action = int(action)
        dx, dy = ACTIONS[action]
        x, y = self._pos
        nx, ny = x + dx, y + dy
        self._t += 1

        reward = -self.step_penalty
        if not self._in_bounds(nx, ny):
            # bump into the wall: stay put
            nx, ny = x, y
        elif (nx, ny) in self.obstacles:
            # stepping into an obstacle: penalty, stay put
            reward -= self.obstacle_penalty
            nx, ny = x, y

        self._pos = (nx, ny)

        terminated = self._pos == self.goal
        if terminated:
            reward += self.goal_reward
        truncated = self._t >= self.max_steps
        done = terminated or truncated

        info = {"terminated": terminated, "truncated": truncated, "pos": self._pos}
        return self._make_obs(), float(reward), bool(done), info

    # Utility
    def render(self) -> str:
        """Return an ASCII picture of the grid (rows = y, cols = x)."""
        rows = []
        for y in range(self.size):
            row = []
            for x in range(self.size):
                cell = (x, y)
                if cell == self._pos:
                    row.append("A")
                elif cell == self.goal:
                    row.append("G")
                elif cell == self.start:
                    row.append("S")
                elif cell in self.obstacles:
                    row.append("#")
                else:
                    row.append(".")
            rows.append(" ".join(row))
        return "\n".join(rows)

    def to_config(self) -> dict:
        return {
            "size": self.size,
            "start": list(self.start),
            "goal": list(self.goal),
            "obstacles": [list(o) for o in sorted(self.obstacles)],
            "max_steps": self.max_steps,
            "step_penalty": self.step_penalty,
            "obstacle_penalty": self.obstacle_penalty,
            "goal_reward": self.goal_reward,
        }

    @classmethod
    def from_config(cls, cfg: dict, seed: int | None = None):
        return cls(
            size=cfg["size"],
            start=tuple(cfg["start"]),
            goal=tuple(cfg["goal"]),
            obstacles=[tuple(o) for o in cfg["obstacles"]],
            max_steps=cfg["max_steps"],
            step_penalty=cfg["step_penalty"],
            obstacle_penalty=cfg["obstacle_penalty"],
            goal_reward=cfg["goal_reward"],
            seed=seed,
        )


if __name__ == "__main__":
    env = GridWorld(size=8)
    print("Grid (S=start, G=goal, #=obstacle):")
    print(env.render())
    obs = env.reset()
    print("obs:", obs)
