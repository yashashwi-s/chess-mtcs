"""
Chess Neural Network — AlphaZero-style with Squeeze-and-Excitation blocks.

Architecture:
  - Input: 22 planes × 8 × 8 (enriched board representation)
  - Backbone: N residual blocks with SE attention
  - Policy head: 4096 move logits (from_sq × to_sq)
  - Value head: scalar ∈ [-1, 1] (win probability from current player's POV)

Designed for Mac MPS training — 128 channels keeps memory reasonable.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_INPUT_PLANES = 22  # Enriched representation (see chess_logic.py)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention (used by Lc0 and modern chess nets)."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, 2 * channels),  # 2× for sigmoid gating (scale + bias)
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, 2 * c, 1, 1)
        scale, bias = y[:, :c], y[:, c:]
        return x * torch.sigmoid(scale) + bias


class ResBlock(nn.Module):
    """Residual block with optional Squeeze-and-Excitation."""

    def __init__(self, num_hidden, use_se=True):
        super().__init__()
        self.conv1 = nn.Conv2d(num_hidden, num_hidden, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(num_hidden)
        self.conv2 = nn.Conv2d(num_hidden, num_hidden, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(num_hidden)
        self.se = SEBlock(num_hidden) if use_se else nn.Identity()

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.bn2(self.conv2(x))
        x = self.se(x)
        x = x + residual
        return F.relu(x, inplace=True)


class ChessNet(nn.Module):
    """
    Chess neural network with SE residual backbone.

    Args:
        num_res_blocks: Number of residual blocks (default: 15 — good speed/quality tradeoff)
        num_hidden: Hidden channel count (default: 128 — fits Mac MPS well)
        use_se: Use Squeeze-and-Excitation in residual blocks
    """

    def __init__(self, num_res_blocks=15, num_hidden=128, use_se=True):
        super().__init__()
        self.start_block = nn.Sequential(
            nn.Conv2d(NUM_INPUT_PLANES, num_hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(num_hidden),
            nn.ReLU(inplace=True),
        )

        self.res_blocks = nn.ModuleList([
            ResBlock(num_hidden, use_se=use_se) for _ in range(num_res_blocks)
        ])

        # Policy Head — predicts move probabilities
        self.policy_head = nn.Sequential(
            nn.Conv2d(num_hidden, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 4096),  # 64×64 possible from→to moves
        )

        # Value Head — predicts position evaluation
        self.value_head = nn.Sequential(
            nn.Conv2d(num_hidden, 4, kernel_size=1, bias=False),
            nn.BatchNorm2d(4),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(4 * 8 * 8, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
            nn.Tanh(),
        )

        self._init_weights()

    def _init_weights(self):
        """He/Kaiming initialization for better training dynamics."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.start_block(x)
        for block in self.res_blocks:
            x = block(x)
        policy = self.policy_head(x)
        value = self.value_head(x)
        return policy, value


# ─── Legacy compatibility ─── #

class AlphaZeroNet(ChessNet):
    """Alias for backward compatibility with existing checkpoints."""

    def __init__(self, num_res_blocks=15, num_hidden=128):
        super().__init__(num_res_blocks=num_res_blocks, num_hidden=num_hidden)


def get_device():
    """Select the best available device (for training with large batches)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def get_inference_device():
    """Select best device for single-sample inference (search/play).

    CPU is ~2× faster than MPS for single-sample forward passes
    because MPS has significant per-kernel-launch overhead.
    CUDA is still faster than CPU for any batch size.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def count_parameters(model):
    """Return total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
