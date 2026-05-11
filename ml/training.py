import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np

class AlphaZeroDataset(Dataset):
    def __init__(self, data):
        """data: list of (state_np[18,8,8], policy_np[4096], value_float) tuples."""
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
    Train the model on a dataset of (state, policy, value) tuples.
    Returns the average loss of the last epoch.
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

            # Policy Loss: Cross-Entropy (target is MCTS visit distribution)
            p_loss = -torch.mean(
                torch.sum(policies * torch.log_softmax(p_pred, dim=1), dim=1)
            )

            # Value Loss: MSE
            v_loss = F.mse_loss(v_pred, values)

            loss = p_loss + v_loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg = total_loss / max(num_batches, 1)
        last_epoch_loss = avg
        print(f"  Epoch {epoch+1}/{epochs}, Loss: {avg:.4f}")

    return last_epoch_loss


if __name__ == "__main__":
    from ml.model import AlphaZeroNet, get_device

    device = get_device()
    model = AlphaZeroNet().to(device)

    # Correct mock data shapes: state=(18,8,8), policy=(4096,), value=scalar
    mock_data = [
        (np.random.rand(18, 8, 8).astype(np.float32),
         np.random.dirichlet(np.ones(4096)).astype(np.float32),
         np.random.uniform(-1, 1))
        for _ in range(200)
    ]

    dataset = AlphaZeroDataset(mock_data)
    train(model, dataset, epochs=5)

    # Save model
    torch.save(model.state_dict(), "ml/checkpoints/model_latest.pt")
    print("Saved to ml/checkpoints/model_latest.pt")
