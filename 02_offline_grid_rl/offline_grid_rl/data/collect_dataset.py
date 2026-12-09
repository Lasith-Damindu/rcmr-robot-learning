"""Generate an offline dataset of transitions from the GridWorld.

The behaviour policy is an epsilon-greedy *expert*: with probability (1 - eps)
it follows a shortest path to the goal (computed with BFS that respects
obstacles), and with probability eps it acts randomly. Varying `eps` lets you
produce expert / medium / mixed quality datasets, which is exactly the regime
offline RL (BC / CQL / IQL) is meant for.

Output: an .npz file with arrays
    observations, actions, rewards, next_observations, terminals
plus the environment config (as JSON) saved alongside.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import deque

import numpy as np

# Allow running as a script (python data/collect_dataset.py) or as a module.
try:
    from ..envs.grid_world import GridWorld, ACTIONS
except ImportError:  # pragma: no cover
    import sys

    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from envs.grid_world import GridWorld, ACTIONS


def bfs_action(env: GridWorld, pos):
    """Return the first action on a shortest path from `pos` to the goal.

    Returns a random action if no path exists (shouldn't happen on the
    default maps, but keeps the collector robust).
    """
    if pos == env.goal:
        return 0
    size = env.size
    start = pos
    visited = {start}
    # queue holds (cell, first_action_taken)
    q = deque()
    for a, (dx, dy) in ACTIONS.items():
        nx, ny = start[0] + dx, start[1] + dy
        nxt = (nx, ny)
        if 0 <= nx < size and 0 <= ny < size and nxt not in env.obstacles:
            q.append((nxt, a))
            visited.add(nxt)
    while q:
        cell, first_a = q.popleft()
        if cell == env.goal:
            return first_a
        for a, (dx, dy) in ACTIONS.items():
            nx, ny = cell[0] + dx, cell[1] + dy
            nxt = (nx, ny)
            if (
                0 <= nx < size
                and 0 <= ny < size
                and nxt not in env.obstacles
                and nxt not in visited
            ):
                visited.add(nxt)
                q.append((nxt, first_a))
    return np.random.randint(env.n_actions)


def collect(env: GridWorld, num_episodes: int, epsilon: float, rng: np.random.Generator):
    obs_buf, act_buf, rew_buf, next_buf, term_buf = [], [], [], [], []
    for _ in range(num_episodes):
        obs = env.reset()
        done = False
        while not done:
            if rng.random() < epsilon:
                action = int(rng.integers(env.n_actions))
            else:
                action = bfs_action(env, env._pos)
            next_obs, reward, done, info = env.step(action)
            obs_buf.append(obs)
            act_buf.append(action)
            rew_buf.append(reward)
            next_buf.append(next_obs)
            # store the *terminal* (goal-reached) flag, not time-limit truncation
            term_buf.append(float(info["terminated"]))
            obs = next_obs
    return {
        "observations": np.asarray(obs_buf, dtype=np.float32),
        "actions": np.asarray(act_buf, dtype=np.int64),
        "rewards": np.asarray(rew_buf, dtype=np.float32),
        "next_observations": np.asarray(next_buf, dtype=np.float32),
        "terminals": np.asarray(term_buf, dtype=np.float32),
    }


def main():
    p = argparse.ArgumentParser(description="Collect an offline GridWorld dataset.")
    p.add_argument("--size", type=int, default=8)
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--epsilon", type=float, default=0.3,
                   help="random-action prob of the behaviour policy "
                        "(0=expert, 1=random, ~0.3=mixed)")
    p.add_argument("--max-steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="datasets/grid_mixed.npz")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    env = GridWorld(size=args.size, max_steps=args.max_steps, seed=args.seed)

    print("Environment map:")
    print(env.render())
    print()

    data = collect(env, args.episodes, args.epsilon, rng)
    n = len(data["observations"])
    success = data["terminals"].sum()
    print(f"Collected {n} transitions over {args.episodes} episodes "
          f"(epsilon={args.epsilon}).")
    print(f"Goal-reaching transitions: {int(success)} "
          f"| mean reward/step: {data['rewards'].mean():.4f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **data)
    cfg_path = os.path.splitext(args.out)[0] + "_env.json"
    with open(cfg_path, "w") as f:
        json.dump(env.to_config(), f, indent=2)
    print(f"Saved dataset -> {args.out}")
    print(f"Saved env config -> {cfg_path}")


if __name__ == "__main__":
    main()
