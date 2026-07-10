"""
Supervised Pretraining — Maximum Elo in 24h.

Trains the neural network on chess positions with either:
  1. Human game moves (from PGN) — good starting point
  2. Stockfish-annotated positions — much stronger labels (recommended)

Features:
  - OneCycleLR schedule (5% warmup, cosine anneal) — no loss spikes
  - Mixed precision training (AMP) for faster throughput
  - Board-flip data augmentation (2× effective data)
  - Label smoothing for policy head
  - Gradient clipping for stability
  - Elo estimation at regular intervals
  - Auto-resume from checkpoints
  - Manual stop anytime (saves checkpoint)

Usage:
    # From PGN (human moves):
    python -u pretrain.py --pgn data/all_games.pgn --epochs 50

    # From Stockfish-annotated data (recommended):
    python -u pretrain.py --load-data data/annotated.npz --epochs 100

    # From previously saved data:
    python -u pretrain.py --load-data data/train_6k.npz --epochs 50

    # Resume interrupted training:
    python -u pretrain.py --load-data data/annotated.npz --epochs 100 --resume

    # Eval only:
    python -u pretrain.py --eval-only
"""
import os
import sys
import time
import signal
import argparse
import json
import math

import chess
import chess.pgn
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from ml.model import ChessNet, get_device, count_parameters
from ml.chess_logic import ChessGame

CHECKPOINT_DIR = "ml/checkpoints"
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "model_latest.pt")
PROGRESS_PATH = os.path.join(CHECKPOINT_DIR, "training_progress.json")

# Global flag for graceful shutdown
_stop_requested = False


def _signal_handler(sig, frame):
    global _stop_requested
    print("\n⚠ Stop requested — finishing current epoch and saving...", flush=True)
    _stop_requested = True


signal.signal(signal.SIGINT, _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)


# ─── Dataset with augmentation ─── #

class ChessDataset(Dataset):
    """Chess dataset with horizontal board flipping for 2× effective data."""

    def __init__(self, states, policies, values, augment=True):
        self.states = states      # (N, C, 8, 8) float32
        self.policies = policies  # (N, 4096) float32
        self.values = values      # (N,) float32
        self.augment = augment
        self.n = len(states)

    def __len__(self):
        return self.n * 2 if self.augment else self.n

    def __getitem__(self, idx):
        if idx < self.n:
            state = self.states[idx]
            policy = self.policies[idx]
            value = self.values[idx]
        else:
            # Augmented: flip board horizontally (mirror files a↔h)
            orig_idx = idx - self.n
            state = np.flip(self.states[orig_idx], axis=2).copy()
            # Mirror the policy
            policy = np.zeros(4096, dtype=np.float32)
            orig_policy = self.policies[orig_idx]
            for move_idx in np.nonzero(orig_policy)[0]:
                from_sq = move_idx // 64
                to_sq = move_idx % 64
                from_rank, from_file = from_sq // 8, from_sq % 8
                to_rank, to_file = to_sq // 8, to_sq % 8
                new_from = from_rank * 8 + (7 - from_file)
                new_to = to_rank * 8 + (7 - to_file)
                policy[new_from * 64 + new_to] = orig_policy[move_idx]
            value = self.values[orig_idx]

        return (
            torch.from_numpy(np.array(state, dtype=np.float32)),
            torch.from_numpy(np.array(policy, dtype=np.float32)),
            torch.tensor([value], dtype=torch.float32),
        )


# ─── PGN Parsing ─── #

def parse_pgn_to_arrays(pgn_path, max_games=None):
    """Parse PGN → numpy arrays with new 22-plane encoding."""
    states_list, policies_list, values_list = [], [], []
    games_parsed = 0
    skipped = 0
    t0 = time.time()

    with open(pgn_path, 'r', errors='replace') as f:
        while True:
            if max_games and games_parsed >= max_games:
                break
            try:
                game = chess.pgn.read_game(f)
            except Exception:
                skipped += 1
                continue
            if game is None:
                break

            result = game.headers.get("Result", "*")
            if result == "1-0":
                outcome = 1.0
            elif result == "0-1":
                outcome = -1.0
            elif result == "1/2-1/2":
                outcome = 0.0
            else:
                continue

            try:
                board = game.board()
                cg = ChessGame(board=board.copy())
                for move in game.mainline_moves():
                    state = cg.get_state_tensor()
                    policy = np.zeros(4096, dtype=np.float32)
                    policy[cg.encode_move(move)] = 1.0
                    value = outcome if board.turn == chess.WHITE else -outcome

                    states_list.append(state)
                    policies_list.append(policy)
                    values_list.append(value)

                    board.push(move)
                    cg = ChessGame(board=board.copy())
            except Exception:
                skipped += 1
                continue

            games_parsed += 1
            if games_parsed % 500 == 0:
                elapsed = time.time() - t0
                print(f"  {games_parsed} games, {len(states_list)} positions "
                      f"({games_parsed/elapsed:.0f} g/s)", flush=True)

    print(f"  Done: {games_parsed} games, {len(states_list)} positions "
          f"in {time.time()-t0:.1f}s (skipped {skipped})", flush=True)

    return (np.array(states_list), np.array(policies_list),
            np.array(values_list, dtype=np.float32))


# ─── Training Loop ─── #

def train_model(model, dataset, epochs, start_epoch=0, lr=0.001,
                batch_size=512, device=None, elo_every=10,
                label_smoothing=0.05):
    """
    Main training loop with:
      - OneCycleLR schedule (5% warmup, cosine anneal)
      - Mixed precision training (AMP)
      - Label smoothing for policy
      - Gradient clipping
      - Elo estimation at regular intervals
      - Graceful shutdown support
    """
    global _stop_requested

    if device is None:
        device = next(model.parameters()).device

    # Mixed precision: autocast on CUDA and MPS, GradScaler only on CUDA
    use_amp = device.type in ('cuda', 'mps')
    scaler = torch.amp.GradScaler() if use_amp and device.type == 'cuda' else None

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        drop_last=False, num_workers=4, pin_memory=True,
                        persistent_workers=True)
    num_batches = len(loader)

    # OneCycleLR: smooth warmup + cosine decay, steps per batch
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, epochs=epochs - start_epoch,
        steps_per_epoch=num_batches,
        pct_start=0.05,        # 5% warmup
        anneal_strategy='cos',
        div_factor=25,         # start_lr = max_lr / 25
        final_div_factor=1000, # end_lr   = max_lr / 1000
    )

    best_elo = 0
    progress = load_progress()
    t_start = time.time()

    for epoch in range(start_epoch + 1, epochs + 1):
        if _stop_requested:
            print(f"\n⚠ Stopping at epoch {epoch-1}", flush=True)
            break

        model.train()
        total_loss = 0.0
        p_loss_sum = 0.0
        v_loss_sum = 0.0
        t_epoch = time.time()

        for batch_idx, (states, policies, values) in enumerate(loader, 1):
            states = states.to(device, non_blocking=True)
            policies = policies.to(device, non_blocking=True)
            values = values.to(device, non_blocking=True)

            optimizer.zero_grad()

            # Mixed precision forward pass
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                p_pred, v_pred = model(states)

                # Policy: cross-entropy with label smoothing
                if label_smoothing > 0:
                    n_classes = p_pred.size(1)
                    smooth_policy = (1 - label_smoothing) * policies + \
                                    label_smoothing / n_classes
                    p_loss = -torch.mean(
                        torch.sum(smooth_policy * torch.log_softmax(p_pred, dim=1), dim=1))
                else:
                    p_loss = -torch.mean(
                        torch.sum(policies * torch.log_softmax(p_pred, dim=1), dim=1))

                # Value: MSE (2× weight — v_loss is ~0.04 vs p_loss ~1.0)
                v_loss = F.mse_loss(v_pred, values)
                loss = p_loss + 2.0 * v_loss

            # Backward with optional GradScaler (CUDA only)
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            # OneCycleLR steps every batch
            scheduler.step()

            total_loss += loss.item()
            p_loss_sum += p_loss.item()
            v_loss_sum += v_loss.item()

            if batch_idx % 100 == 0 or batch_idx == num_batches:
                elapsed_epoch = time.time() - t_epoch
                eta = elapsed_epoch / batch_idx * (num_batches - batch_idx)
                print(f"\r  [{batch_idx:4d}/{num_batches}] "
                      f"loss={loss.item():.4f} ETA={eta:.0f}s",
                      end="", flush=True)

        avg_loss = total_loss / num_batches
        avg_p = p_loss_sum / num_batches
        avg_v = v_loss_sum / num_batches
        epoch_time = time.time() - t_epoch
        remaining = epoch_time * (epochs - epoch)
        current_lr = optimizer.param_groups[0]['lr']

        print(f"\n  Epoch {epoch:3d}/{epochs} │ "
              f"Loss: {avg_loss:.4f} (P:{avg_p:.4f} V:{avg_v:.4f}) │ "
              f"LR: {current_lr:.6f} │ "
              f"Time: {epoch_time:.0f}s │ "
              f"ETA: {remaining/3600:.1f}h", flush=True)

        # Save checkpoint every epoch
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        torch.save(model.state_dict(), CHECKPOINT_PATH)
        if epoch % 10 == 0:
            torch.save(model.state_dict(),
                       os.path.join(CHECKPOINT_DIR, f"epoch_{epoch:03d}.pt"))

        # Update progress
        progress["epoch"] = epoch
        progress["loss"] = avg_loss
        progress["policy_loss"] = avg_p
        progress["value_loss"] = avg_v
        progress.setdefault("loss_history", []).append({
            "epoch": epoch, "loss": avg_loss, "p_loss": avg_p, "v_loss": avg_v
        })
        save_progress(progress)

        # Elo estimation at regular intervals
        if epoch % elo_every == 0:
            print(f"\n  ▶ Elo estimation at epoch {epoch}...", flush=True)
            elo = run_quick_elo(model, device)
            progress.setdefault("elo_history", []).append({
                "epoch": epoch, "elo": elo
            })
            save_progress(progress)

            if elo > best_elo:
                best_elo = elo
                torch.save(model.state_dict(),
                           os.path.join(CHECKPOINT_DIR, "model_best_elo.pt"))
                print(f"    ★ New best Elo: {elo}! Saved model_best_elo.pt",
                      flush=True)

            print(f"    Elo: {elo} (best: {best_elo})", flush=True)

    return avg_loss


def run_quick_elo(model, device):
    """Run fast Elo estimation (greedy policy, no search)."""
    from ml.elo_estimator import run_elo_estimation
    model.eval()
    result = run_elo_estimation(model, device, num_games=20, use_search=False)
    model.train()
    return result['average_elo']


def load_progress():
    if os.path.exists(PROGRESS_PATH):
        with open(PROGRESS_PATH) as f:
            return json.load(f)
    return {}


def save_progress(progress):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    with open(PROGRESS_PATH, 'w') as f:
        json.dump(progress, f, indent=2)


# ─── Main ─── #

def main():
    parser = argparse.ArgumentParser(description="Chess Engine Pretraining")
    parser.add_argument("--pgn", type=str, help="Path to PGN file")
    parser.add_argument("--max-games", type=int, default=100000)
    parser.add_argument("--load-data", type=str, help="Load from .npz")
    parser.add_argument("--save-data", type=str, help="Save parsed data to .npz")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--elo-every", type=int, default=10,
                        help="Run Elo estimation every N epochs")

    parser.add_argument("--no-augment", action="store_true",
                        help="Disable board-flip augmentation")
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--model-blocks", type=int, default=15,
                        help="Number of residual blocks")
    parser.add_argument("--model-channels", type=int, default=128,
                        help="Hidden channel count")
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {device}", flush=True)

    # ─── Eval only ─── #
    if args.eval_only:
        model = ChessNet(num_res_blocks=args.model_blocks,
                         num_hidden=args.model_channels).to(device)
        if os.path.exists(CHECKPOINT_PATH):
            model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device,
                                             weights_only=True))
        model.eval()
        print("Running Elo estimation with search...", flush=True)
        from ml.elo_estimator import run_elo_estimation
        result = run_elo_estimation(model, device, num_games=30, use_search=True)
        print(f"\nElo: {result['average_elo']}", flush=True)
        return

    # ─── Load data ─── #
    if args.load_data:
        print(f"Loading {args.load_data}...", flush=True)
        data = np.load(args.load_data)
        states, policies, values = data['states'], data['policies'], data['values']
        print(f"  {len(states)} positions loaded", flush=True)

        # Check if data needs re-encoding (18 planes → 22 planes)
        if states.shape[1] == 18:
            print("  ⚠ Data has 18 planes (old format). Re-encoding is needed.", flush=True)
            print("  Re-encoding positions with 22-plane representation...", flush=True)
            states = _reencode_states(states)
            print(f"  Done. New shape: {states.shape}", flush=True)

    elif args.pgn:
        print(f"Parsing {args.pgn}...", flush=True)
        states, policies, values = parse_pgn_to_arrays(
            args.pgn, max_games=args.max_games)
        if args.save_data:
            np.savez_compressed(args.save_data,
                                states=states, policies=policies, values=values)
            print(f"  Saved to {args.save_data}", flush=True)
    else:
        print("ERROR: Provide --pgn or --load-data")
        return

    # ─── Build dataset ─── #
    augment = not args.no_augment
    dataset = ChessDataset(states, policies, values, augment=augment)
    effective_size = len(dataset)
    print(f"  Dataset: {len(states)} base + {'augmented' if augment else 'no aug'} "
          f"= {effective_size} effective positions", flush=True)

    # ─── Model ─── #
    model = ChessNet(num_res_blocks=args.model_blocks,
                     num_hidden=args.model_channels).to(device)
    print(f"  Model: {args.model_blocks} blocks, {args.model_channels} channels, "
          f"{count_parameters(model):,} parameters", flush=True)

    start_epoch = 0
    if args.resume and os.path.exists(CHECKPOINT_PATH):
        model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device,
                                         weights_only=True))
        progress = load_progress()
        start_epoch = progress.get("epoch", 0)
        print(f"✓ Resumed from epoch {start_epoch}", flush=True)
    else:
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        print("Starting from scratch", flush=True)

    remaining_epochs = args.epochs - start_epoch
    batches_per_epoch = (effective_size + args.batch_size - 1) // args.batch_size

    print(f"\n{'='*65}")
    print(f"  CHESS ENGINE TRAINING")
    print(f"  Epochs: {start_epoch+1} → {args.epochs} ({remaining_epochs} remaining)")
    print(f"  Data: {effective_size} positions, {batches_per_epoch} batches/epoch")
    print(f"  LR: {args.lr} (OneCycleLR, 5% warmup + cosine anneal)")
    print(f"  Elo check: every {args.elo_every} epochs")
    print(f"  Press Ctrl+C to stop gracefully")
    print(f"{'='*65}\n", flush=True)

    train_model(model, dataset, epochs=args.epochs, start_epoch=start_epoch,
                lr=args.lr, batch_size=args.batch_size, device=device,
                elo_every=args.elo_every,
                label_smoothing=args.label_smoothing)

    # Final save
    torch.save(model.state_dict(), CHECKPOINT_PATH)
    torch.save(model.state_dict(),
               os.path.join(CHECKPOINT_DIR, "model_final.pt"))
    print(f"\n✓ Training complete! Final model saved.", flush=True)

    # Final Elo
    print("\nFinal Elo estimation...", flush=True)
    model.eval()
    elo = run_quick_elo(model, device)
    print(f"Final Elo: {elo}", flush=True)


def _reencode_states(old_states):
    """Re-encode 18-plane states to 22-plane format.

    For old data we can only fill planes 0-14 (pieces + turn + castling).
    Planes 15-21 (en passant, clocks, attacks, king zones) will be zero
    since we don't have the full board state. This is fine — the model
    will learn to ignore those planes for old data.
    """
    n = len(old_states)
    from ml.chess_logic import NUM_PLANES
    new_states = np.zeros((n, NUM_PLANES, 8, 8), dtype=np.float32)
    # Copy the first 15 planes (pieces + turn + castling) directly
    new_states[:, :15, :, :] = old_states[:, :15, :, :]
    return new_states


if __name__ == "__main__":
    main()
