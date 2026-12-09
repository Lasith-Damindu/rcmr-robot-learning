"""In-memory replay buffer that loads a saved offline dataset."""

from __future__ import annotations

import numpy as np
import torch


class OfflineDataset:
    def __init__(self, npz_path: str, device: str = "cpu"):
        data = np.load(npz_path)
        self.observations = torch.as_tensor(data["observations"], dtype=torch.float32)
        self.actions = torch.as_tensor(data["actions"], dtype=torch.long)
        self.rewards = torch.as_tensor(data["rewards"], dtype=torch.float32)
        self.next_observations = torch.as_tensor(
            data["next_observations"], dtype=torch.float32
        )
        self.terminals = torch.as_tensor(data["terminals"], dtype=torch.float32)
        self.device = device
        self.size = len(self.observations)
        self.obs_dim = self.observations.shape[1]
        self.n_actions = int(self.actions.max().item()) + 1

    def __len__(self):
        return self.size

    def sample(self, batch_size: int):
        idx = torch.randint(0, self.size, (batch_size,))
        return {
            "obs": self.observations[idx].to(self.device),
            "actions": self.actions[idx].to(self.device),
            "rewards": self.rewards[idx].to(self.device),
            "next_obs": self.next_observations[idx].to(self.device),
            "terminals": self.terminals[idx].to(self.device),
        }

    def stats(self) -> dict:
        return {
            "transitions": self.size,
            "obs_dim": self.obs_dim,
            "n_actions": self.n_actions,
            "mean_reward": float(self.rewards.mean()),
            "frac_terminal": float(self.terminals.mean()),
        }
