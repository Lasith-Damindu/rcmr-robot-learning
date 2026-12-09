"""Common base class and helpers for all agents."""

from __future__ import annotations

import numpy as np
import torch


def soft_update(target: torch.nn.Module, source: torch.nn.Module, tau: float):
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.data.mul_(1.0 - tau).add_(tau * sp.data)


def hard_update(target: torch.nn.Module, source: torch.nn.Module):
    target.load_state_dict(source.state_dict())


class BaseAgent:
    """Interface shared by every agent.

    Subclasses must implement `update(batch)` and `_act(obs_tensor, deterministic)`.
    """

    def __init__(self, obs_dim: int, n_actions: int, device: str = "cpu"):
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.device = device

    # Acting
    def _act(self, obs_tensor: torch.Tensor, deterministic: bool) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def select_action(self, obs: np.ndarray, deterministic: bool = True) -> int:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if obs_t.ndim == 1:
            obs_t = obs_t.unsqueeze(0)
        action = self._act(obs_t, deterministic)
        return int(action.squeeze(0).item())

    # Learning
    def update(self, batch: dict) -> dict:
        raise NotImplementedError

    # Persistence
    def state_dict(self) -> dict:
        raise NotImplementedError

    def load_state_dict(self, sd: dict):
        raise NotImplementedError

    def save(self, path: str):
        torch.save(self.state_dict(), path)

    def load(self, path: str):
        self.load_state_dict(torch.load(path, map_location=self.device))
