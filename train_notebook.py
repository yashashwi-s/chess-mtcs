"""
AlphaZero Self-Play Trainer — Pure Python, single process.
Designed for Kaggle/Colab notebooks. No Go engine, no gRPC, no bridge.
Uses Python MCTS with direct model access for maximum simplicity.

Usage in notebook:
    !pip install python-chess
    !git clone https://github.com/yashashwi-s/chess-mtcs.git
    %cd chess-mtcs
    !python train_notebook.py --hours 11 --workers 4 --sims 25
"""
import os
import sys
import time
import argparse
import threading
import random
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch
import numpy as np
import chess

from ml.model import AlphaZeroNet, get_device
from ml.chess_logic import ChessGame
from ml.training import AlphaZeroDataset, train as train_model

# ─── Config ─── #
CHECKPOINT_DIR = "ml/checkpoints"
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "model_latest.pt")
MAX_REPLAY_BUFFER = 100_000
MAX_MOVES_PER_GAME = 150
TRAIN_EVERY_N_GAMES = 5
MIN_EXAMPLES = 128
TRAIN_EPOCHS = 3
ELO_INTERVAL_GAMES = 50  # Run Elo every 50 games


# ─── Pure Python MCTS (no gRPC, direct model call) ─── #

class FastPythonMCTS:
    """MCTS with direct model inference — no network overhead."""

    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.rng = random.Random()

    @torch.no_grad()
    def _predict_batch(self, games):
        """Batch predict multiple game states at once."""
        states = np.stack([g.get_state_tensor() for g in games])
        t = torch.from_numpy(states).to(self.device)
        p_logits, values = self.model(t)
        policies = torch.softmax(p_logits, dim=1).cpu().numpy()
        values = values.cpu().numpy().flatten()
        return policies, values

    @torch.no_grad()
    def _predict_single(self, game):
        state = game.get_state_tensor()
        t = torch.from_numpy(state).unsqueeze(0).to(self.device)
        p_logits, value = self.model(t)
        policy = torch.softmax(p_logits, dim=1).cpu().numpy().flatten()
        return policy, value.item()

    def search(self, game, num_simulations=25, temperature=1.0):
        """Run MCTS and return (move, policy_4096)."""
        root = {"children": {}, "visits": 0, "value": 0.0, "prior": 1.0,
                "game": game, "terminal": False}

        # Expand root
        policy, value = self._predict_single(game)
        self._expand_node(root, game, policy)
        self._add_dirichlet_noise(root)

        for _ in range(num_simulations):
            node = root
            path = [node]

            # Select
            while node["children"] and not node["terminal"]:
                node = self._select_child(node)
                path.append(node)

            # Expand & evaluate
            if node["terminal"]:
                board = node["game"].board
                result = board.result()
                if result == '1-0':
                    value = 1.0 if board.turn == chess.BLACK else -1.0
                elif result == '0-1':
                    value = 1.0 if board.turn == chess.WHITE else -1.0
                else:
                    value = 0.0
            elif not node["children"]:
                policy, value = self._predict_single(node["game"])
                self._expand_node(node, node["game"], policy)

            # Backprop
            for n in reversed(path):
                n["visits"] += 1
                n["value"] += value
                value = -value

        # Build policy from visit counts
        policy_out = np.zeros(4096, dtype=np.float32)
        for move_idx, child in root["children"].items():
            policy_out[move_idx] = child["visits"]

        total = policy_out.sum()
        if total > 0:
            if temperature < 0.01:
                best = np.argmax(policy_out)
                policy_out = np.zeros(4096, dtype=np.float32)
                policy_out[best] = 1.0
            else:
                policy_out = policy_out ** (1.0 / temperature)
                policy_out /= policy_out.sum()

        # Sample move
        if policy_out.sum() > 0:
            chosen = np.random.choice(4096, p=policy_out)
        else:
            legal = list(game.board.legal_moves)
            if not legal:
                return None, policy_out
            chosen = game.encode_move(random.choice(legal))

        move = game.decode_move(chosen)
        if move not in game.board.legal_moves:
            best_visits = -1
            for mv in game.board.legal_moves:
                idx = game.encode_move(mv)
                c = root["children"].get(idx)
                if c and c["visits"] > best_visits:
                    best_visits = c["visits"]
                    move = mv

        # Normalize policy for training target
        visit_policy = np.zeros(4096, dtype=np.float32)
        for move_idx, child in root["children"].items():
            visit_policy[move_idx] = child["visits"]
        vs = visit_policy.sum()
        if vs > 0:
            visit_policy /= vs

        return move, visit_policy

    def _expand_node(self, node, game, policy):
        legal_moves = list(game.board.legal_moves)
        if not legal_moves:
            node["terminal"] = True
            return

        policy_sum = sum(policy[game.encode_move(mv)] for mv in legal_moves)
        if policy_sum == 0:
            policy_sum = 1.0

        for mv in legal_moves:
            idx = game.encode_move(mv)
            child_game = game.clone()
            child_game.board.push(mv)
            node["children"][idx] = {
                "children": {},
                "visits": 0,
                "value": 0.0,
                "prior": policy[idx] / policy_sum,
                "game": child_game,
                "terminal": child_game.board.is_game_over(),
            }

    def _select_child(self, node):
        best = None
        best_ucb = -float('inf')
        parent_visits = node["visits"]
        for child in node["children"].values():
            q = child["value"] / max(child["visits"], 1)
            u = 1.41 * child["prior"] * (parent_visits ** 0.5) / (1 + child["visits"])
            ucb = q + u
            if ucb > best_ucb:
                best_ucb = ucb
                best = child
        return best

    def _add_dirichlet_noise(self, root, epsilon=0.25, alpha=0.3):
        children = list(root["children"].values())
        if not children:
            return
        noise = np.random.dirichlet([alpha] * len(children))
        for i, child in enumerate(children):
            child["prior"] = (1 - epsilon) * child["prior"] + epsilon * noise[i]


# ─── Self-Play Worker ─── #

def play_one_game(model, device, num_sims=25):
    """Play a single self-play game, return list of (state, policy, value) tuples."""
    mcts = FastPythonMCTS(model, device)
    game = ChessGame()
    history = []

    for move_num in range(MAX_MOVES_PER_GAME):
        if game.board.is_game_over():
            break

        state = game.get_state_tensor().copy()
        temp = 1.0 if move_num < 20 else 0.05
        move, policy = mcts.search(game, num_simulations=num_sims, temperature=temp)

        if move is None:
            break

        is_white = game.board.turn == chess.WHITE
        history.append((state, policy, is_white))
        game.board.push(move)

    # Determine outcome
    result = game.board.result()
    if result == '1-0':
        outcome = 1.0
    elif result == '0-1':
        outcome = -1.0
    else:
        outcome = 0.0

    # Convert to training examples with value from current player's perspective
    examples = []
    for state, policy, is_white in history:
        value = outcome if is_white else -outcome
        examples.append((state, policy, value))

    return examples, len(history), outcome


# ─── Main Training Loop ─── #

def main():
    parser = argparse.ArgumentParser(description="AlphaZero Notebook Trainer")
    parser.add_argument("--hours", type=float, default=11,
                        help="Hours to train (default: 11 for Kaggle)")
    parser.add_argument("--sims", type=int, default=25,
                        help="MCTS simulations per move")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel self-play games (use 1 for GPU)")
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {device}")

    model = AlphaZeroNet().to(device)

    # Auto-load checkpoint
    if os.path.exists(CHECKPOINT_PATH):
        model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device,
                                         weights_only=True))
        print(f"✓ Loaded {CHECKPOINT_PATH}")
    else:
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        print("✗ No checkpoint — random weights.")

    replay_buffer = deque(maxlen=MAX_REPLAY_BUFFER)
    total_games = 0
    total_examples = 0
    training_iters = 0
    latest_loss = 0.0
    start_time = time.time()
    deadline = start_time + args.hours * 3600

    print(f"\n{'='*55}")
    print(f"  AlphaZero Training — {args.hours}h, {args.sims} sims, {device}")
    print(f"{'='*55}\n")

    while time.time() < deadline:
        # ─── Self-play phase ─── #
        model.eval()
        games_this_batch = max(args.workers, 1)
        batch_examples = []

        for g in range(games_this_batch):
            t0 = time.time()
            examples, num_moves, outcome = play_one_game(
                model, device, num_sims=args.sims)
            elapsed = time.time() - t0

            outcome_str = {1.0: "W", -1.0: "B", 0.0: "D"}[outcome]
            print(f"  Game {total_games+1}: {num_moves} moves, "
                  f"{outcome_str}, {elapsed:.1f}s "
                  f"({elapsed/max(num_moves,1)*1000:.0f}ms/move)")

            batch_examples.extend(examples)
            total_games += 1

        replay_buffer.extend(batch_examples)
        total_examples += len(batch_examples)

        # ─── Train phase ─── #
        if (total_games % TRAIN_EVERY_N_GAMES == 0 and
                len(replay_buffer) >= MIN_EXAMPLES):
            print(f"\n  ▶ Training iter {training_iters+1} "
                  f"({len(replay_buffer)} examples)...")
            model.train()
            dataset = AlphaZeroDataset(list(replay_buffer))
            latest_loss = train_model(model, dataset, epochs=TRAIN_EPOCHS)
            model.eval()
            training_iters += 1

            # Save checkpoint
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            numbered = os.path.join(
                CHECKPOINT_DIR, f"model_iter{training_iters:04d}.pt")
            torch.save(model.state_dict(), numbered)
            print(f"  ✓ Saved checkpoint (loss: {latest_loss:.4f})\n")

        # ─── Elo check ─── #
        if total_games > 0 and total_games % ELO_INTERVAL_GAMES == 0:
            print(f"\n  ▶ Running Elo estimation...")
            try:
                from ml.elo_estimator import run_elo_estimation
                model.eval()
                result = run_elo_estimation(
                    model, device, num_games=20, simulations=15,
                    checkpoint_dir=CHECKPOINT_DIR)
                print(f"  ✓ Estimated Elo: {result['average_elo']}\n")
            except Exception as e:
                print(f"  ✗ Elo error: {e}\n")

        # ─── Stats ─── #
        elapsed_total = time.time() - start_time
        remaining = deadline - time.time()
        hrs = int(elapsed_total // 3600)
        mins = int((elapsed_total % 3600) // 60)
        gps = total_games / elapsed_total if elapsed_total > 0 else 0

        print(f"  [{hrs:02d}:{mins:02d}] Games:{total_games} "
              f"Examples:{total_examples} Iters:{training_iters} "
              f"Loss:{latest_loss:.4f} "
              f"Speed:{gps:.2f}g/s "
              f"Remaining:{remaining/3600:.1f}h")

    # Final save
    torch.save(model.state_dict(), CHECKPOINT_PATH)
    print(f"\n{'='*55}")
    print(f"  Training complete! {total_games} games, "
          f"{training_iters} training iterations")
    print(f"  Final checkpoint: {CHECKPOINT_PATH}")
    print(f"{'='*55}")

    # Final Elo
    print("\nRunning final Elo estimation...")
    try:
        from ml.elo_estimator import run_elo_estimation
        model.eval()
        result = run_elo_estimation(
            model, device, num_games=30, simulations=25,
            checkpoint_dir=CHECKPOINT_DIR)
        print(f"Final Elo: {result['average_elo']}")
    except Exception as e:
        print(f"Elo error: {e}")


if __name__ == "__main__":
    main()
