"""Reusable network building blocks (shared by every agent)."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


def mlp(in_dim: int, out_dim: int, hidden: Sequence[int] = (128, 128)) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = in_dim
    for h in hidden:
        layers += [nn.Linear(last, h), nn.ReLU()]
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class QNetwork(nn.Module):
    """State -> Q-value for every discrete action."""

    def __init__(self, obs_dim: int, n_actions: int, hidden=(128, 128)):
        super().__init__()
        self.net = mlp(obs_dim, n_actions, hidden)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class TwinQNetwork(nn.Module):
    """Two independent Q-heads (clipped double-Q, used by SAC / TD3 / IQL)."""

    def __init__(self, obs_dim: int, n_actions: int, hidden=(128, 128)):
        super().__init__()
        self.q1 = QNetwork(obs_dim, n_actions, hidden)
        self.q2 = QNetwork(obs_dim, n_actions, hidden)

    def forward(self, obs: torch.Tensor):
        return self.q1(obs), self.q2(obs)


class ValueNetwork(nn.Module):
    """State -> scalar V(s) (used by IQL)."""

    def __init__(self, obs_dim: int, hidden=(128, 128)):
        super().__init__()
        self.net = mlp(obs_dim, 1, hidden)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


class CategoricalPolicy(nn.Module):
    """State -> categorical distribution over discrete actions."""

    def __init__(self, obs_dim: int, n_actions: int, hidden=(128, 128)):
        super().__init__()
        self.net = mlp(obs_dim, n_actions, hidden)

    def logits(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

    def forward(self, obs: torch.Tensor):
        return torch.distributions.Categorical(logits=self.logits(obs))

    def probs(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.logits(obs), dim=-1)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        logits = self.logits(obs)
        if deterministic:
            return logits.argmax(dim=-1)
        return torch.distributions.Categorical(logits=logits).sample()
