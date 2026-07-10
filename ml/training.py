"""
Training utilities — Dataset class and basic training loop.
Used by pretrain.py for the core training step.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np


class AlphaZeroDataset(Dataset):
    """Simple dataset of (state, policy, value) tuples."""

    def __init__(self, data):
        """data: list of (state_np, policy_np, value_float) tuples."""
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        state, policy, value = self.data[idx]
        return (
            torch.from_numpy(np.array(state, dtype=np.float32)),
            torch.from_numpy(np.array(policy, dtype=np.float32)),
            torch.tensor([value], dtype=torch.float32),
        )


def train(model, dataset, epochs=10, lr=0.001, batch_size=64):
    """
    Basic training loop. Returns average loss of last epoch.
    For production use, see pretrain.py which has LR scheduling,
    label smoothing, gradient clipping, and Elo estimation.
    """
    device = next(model.parameters()).device
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    model.train()
    last_epoch_loss = 0.0
    for epoch in range(epochs):
        total_loss = 0.0
        num_batches = 0
        for states, policies, values in loader:
            states = states.to(device)
            policies = policies.to(device)
            values = values.to(device)

            optimizer.zero_grad()
            p_pred, v_pred = model(states)

            p_loss = -torch.mean(
                torch.sum(policies * torch.log_softmax(p_pred, dim=1), dim=1))
            v_loss = F.mse_loss(v_pred, values)
            loss = p_loss + v_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg = total_loss / max(num_batches, 1)
        last_epoch_loss = avg
        print(f"  Epoch {epoch+1}/{epochs}, Loss: {avg:.4f}")

    return last_epoch_loss
