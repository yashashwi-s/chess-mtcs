"""
Elo Estimator — plays the trained model against calibrated opponents
and estimates its rating with confidence intervals.

Opponents (ordered by strength):
  1. Random Player (~100 Elo)
  2. Heuristic Player (~600 Elo) — material + PST
  3. Stockfish Depth 1 (~1000 Elo)
  4. Stockfish Depth 2 (~1300 Elo)
  5. Stockfish Depth 3 (~1500 Elo)
  6. Stockfish Depth 5 (~1800 Elo)

The engine can play with:
  - Greedy policy (fast, no search) — for quick checks during training
  - Alpha-beta search (slow, strong) — for accurate rating
"""
import os
import csv
import time
import math
import random
import chess
import chess.engine
import numpy as np
import torch
from datetime import datetime

from ml.chess_logic import ChessGame


# ─── Baseline Opponents ─── #

class RandomPlayer:
    """Plays a uniformly random legal move."""
    name = "Random"
    estimated_elo = 100

    def choose_move(self, board: chess.Board):
        legal = list(board.legal_moves)
        return random.choice(legal) if legal else None

    def close(self):
        pass


class HeuristicPlayer:
    """Material + piece-square table heuristic with 1-ply lookahead. ~600 Elo."""
    name = "Heuristic"
    estimated_elo = 600

    PIECE_VALUES = {
        chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
        chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0,
    }

    PST_PAWN = [
         0,  0,  0,  0,  0,  0,  0,  0,
        50, 50, 50, 50, 50, 50, 50, 50,
        10, 10, 20, 30, 30, 20, 10, 10,
         5,  5, 10, 25, 25, 10,  5,  5,
         0,  0,  0, 20, 20,  0,  0,  0,
         5, -5,-10,  0,  0,-10, -5,  5,
         5, 10, 10,-20,-20, 10, 10,  5,
         0,  0,  0,  0,  0,  0,  0,  0,
    ]

    PST_KNIGHT = [
        -50,-40,-30,-30,-30,-30,-40,-50,
        -40,-20,  0,  0,  0,  0,-20,-40,
        -30,  0, 10, 15, 15, 10,  0,-30,
        -30,  5, 15, 20, 20, 15,  5,-30,
        -30,  0, 15, 20, 20, 15,  0,-30,
        -30,  5, 10, 15, 15, 10,  5,-30,
        -40,-20,  0,  5,  5,  0,-20,-40,
        -50,-40,-30,-30,-30,-30,-40,-50,
    ]

    def _evaluate_board(self, board: chess.Board) -> float:
        if board.is_checkmate():
            return -99999 if board.turn == chess.WHITE else 99999
        if board.is_game_over():
            return 0

        score = 0
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece is None:
                continue
            val = self.PIECE_VALUES.get(piece.piece_type, 0)
            if piece.piece_type == chess.PAWN:
                sq_idx = square if piece.color == chess.WHITE else chess.square_mirror(square)
                val += self.PST_PAWN[sq_idx] * 0.5
            elif piece.piece_type == chess.KNIGHT:
                sq_idx = square if piece.color == chess.WHITE else chess.square_mirror(square)
                val += self.PST_KNIGHT[sq_idx] * 0.5
            if piece.color == chess.WHITE:
                score += val
            else:
                score -= val
        return score

    def choose_move(self, board: chess.Board):
        legal = list(board.legal_moves)
        if not legal:
            return None
        is_white = board.turn == chess.WHITE
        best_move = legal[0]
        best_eval = -999999 if is_white else 999999
        for mv in legal:
            board.push(mv)
            ev = self._evaluate_board(board)
            board.pop()
            if is_white and ev > best_eval:
                best_eval = ev
                best_move = mv
            elif not is_white and ev < best_eval:
                best_eval = ev
                best_move = mv
        return best_move

    def close(self):
        pass


class StockfishPlayer:
    """Stockfish at a fixed depth — calibrated strength opponent."""

    def __init__(self, depth=1, stockfish_path=None):
        self.depth = depth
        self.estimated_elo = {1: 1000, 2: 1300, 3: 1500, 5: 1800, 8: 2200}.get(depth, 1000 + depth * 200)
        self.name = f"SF-d{depth}"

        if stockfish_path is None:
            from ml.stockfish_annotator import find_stockfish
            stockfish_path = find_stockfish()

        if stockfish_path is None:
            raise RuntimeError("Stockfish not found!")

        self.engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)

    def choose_move(self, board: chess.Board):
        result = self.engine.play(board, chess.engine.Limit(depth=self.depth))
        return result.move

    def close(self):
        try:
            self.engine.quit()
        except Exception:
            pass


# ─── Neural Net Players ─── #

class NeuralPlayer:
    """Plays using the neural network's policy head (greedy, no search). Fast."""
    name = "Neural-Greedy"

    def __init__(self, model, device):
        self.model = model
        self.device = device

    @torch.no_grad()
    def choose_move(self, board: chess.Board):
        game = ChessGame(board=board.copy())
        state = game.get_state_tensor()
        t = torch.from_numpy(state).unsqueeze(0).to(self.device)
        policy_logits, _ = self.model(t)
        policy = torch.softmax(policy_logits, dim=1).cpu().numpy().flatten()

        best_move = None
        best_prob = -1.0
        for mv in board.legal_moves:
            idx = game.encode_move(mv)
            if policy[idx] > best_prob:
                best_prob = policy[idx]
                best_move = mv
        return best_move

    def close(self):
        pass


class NeuralSearchPlayer:
    """Plays using neural network + alpha-beta search. Slower but stronger."""
    name = "Neural-Search"

    def __init__(self, model, device, time_per_move=2.0):
        from ml.alpha_beta import AlphaBetaSearch
        self.search = AlphaBetaSearch(model, device, max_time=time_per_move)

    def choose_move(self, board: chess.Board):
        info = self.search.search(board, max_depth=64)
        return info.best_move

    def close(self):
        pass


# ─── Elo Calculation ─── #

def estimate_elo(wins, draws, losses, opponent_elo):
    """Estimate Elo from match results against a known-Elo opponent."""
    total = wins + draws + losses
    if total == 0:
        return opponent_elo
    score = (wins + 0.5 * draws) / total
    if score <= 0.001:
        return opponent_elo - 400
    if score >= 0.999:
        return opponent_elo + 400
    elo_diff = -400 * math.log10(1.0 / score - 1.0)
    return opponent_elo + elo_diff


def elo_confidence_interval(wins, draws, losses, opponent_elo, confidence=0.95):
    """Estimate Elo with ± confidence interval."""
    total = wins + draws + losses
    if total == 0:
        return opponent_elo, 200

    score = (wins + 0.5 * draws) / total
    # Wald interval for proportion
    import scipy.stats as st
    z = st.norm.ppf(1 - (1 - confidence) / 2) if 'scipy' in dir() else 1.96

    se = math.sqrt(score * (1 - score) / total) if 0 < score < 1 else 0.1
    # Convert SE in score to SE in Elo
    if 0.01 < score < 0.99:
        # Derivative of Elo formula
        elo_se = 400 * se / (score * (1 - score) * math.log(10))
    else:
        elo_se = 200

    elo = estimate_elo(wins, draws, losses, opponent_elo)
    margin = 1.96 * elo_se
    return elo, margin


def play_match(player_white, player_black, max_moves=150):
    """Play a single game. Returns: 1.0 (white wins), -1.0 (black wins), 0.0 (draw)."""
    board = chess.Board()
    for _ in range(max_moves):
        if board.is_game_over():
            break
        if board.turn == chess.WHITE:
            move = player_white.choose_move(board)
        else:
            move = player_black.choose_move(board)
        if move is None or move not in board.legal_moves:
            return -1.0 if board.turn == chess.WHITE else 1.0
        board.push(move)

    result = board.result()
    if result == '1-0':
        return 1.0
    elif result == '0-1':
        return -1.0
    return 0.0


# ─── Main Evaluation ─── #

def run_elo_estimation(model, device, num_games=20, use_search=False,
                       time_per_move=2.0, checkpoint_dir="ml/checkpoints"):
    """
    Run Elo estimation against multiple opponents.

    Args:
        model: Trained chess model
        device: torch device
        num_games: Games per opponent (split half white/half black)
        use_search: Use alpha-beta search (slower but more accurate)
        time_per_move: Seconds per move for search mode
        checkpoint_dir: Where to save results

    Returns dict with results and estimated Elo.
    """
    if use_search:
        engine_player = NeuralSearchPlayer(model, device, time_per_move)
    else:
        engine_player = NeuralPlayer(model, device)

    # Build opponent list
    opponents = [RandomPlayer(), HeuristicPlayer()]

    # Try to add Stockfish opponents
    try:
        from ml.stockfish_annotator import find_stockfish
        sf_path = find_stockfish()
        if sf_path:
            opponents.append(StockfishPlayer(depth=1, stockfish_path=sf_path))
            opponents.append(StockfishPlayer(depth=2, stockfish_path=sf_path))
            opponents.append(StockfishPlayer(depth=3, stockfish_path=sf_path))
    except Exception as e:
        print(f"  ⚠ Stockfish not available for Elo estimation: {e}")

    results = {}
    elo_estimates = []

    for opponent in opponents:
        wins, draws, losses = 0, 0, 0
        games_per_side = num_games // 2

        print(f"  Testing vs {opponent.name} ({opponent.estimated_elo} Elo) ...",
              flush=True)

        # Play as White
        for i in range(games_per_side):
            result = play_match(engine_player, opponent)
            if result == 1.0:
                wins += 1
            elif result == 0.0:
                draws += 1
            else:
                losses += 1

        # Play as Black
        for i in range(games_per_side):
            result = play_match(opponent, engine_player)
            if result == -1.0:
                wins += 1
            elif result == 0.0:
                draws += 1
            else:
                losses += 1

        elo = estimate_elo(wins, draws, losses, opponent.estimated_elo)
        results[opponent.name] = {
            'wins': wins, 'draws': draws, 'losses': losses,
            'score': f"{wins}W/{draws}D/{losses}L",
            'estimated_elo': round(elo),
            'opponent_elo': opponent.estimated_elo,
        }
        elo_estimates.append(elo)
        print(f"    vs {opponent.name}: {wins}W/{draws}D/{losses}L → "
              f"Est. Elo: {round(elo)}", flush=True)

        opponent.close()

    engine_player.close()

    # Average Elo (weighted by opponent strength for better estimate)
    avg_elo = round(sum(elo_estimates) / len(elo_estimates))
    print(f"  ═══ Average Estimated Elo: {avg_elo} ═══")

    # Log to CSV
    os.makedirs(checkpoint_dir, exist_ok=True)
    log_path = os.path.join(checkpoint_dir, "elo_log.csv")
    write_header = not os.path.exists(log_path)
    with open(log_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(['timestamp', 'avg_elo', 'mode'] +
                            [f'vs_{name}_elo' for name in results] +
                            [f'vs_{name}_score' for name in results])
        row = [
            datetime.now().isoformat(),
            avg_elo,
            'search' if use_search else 'greedy',
        ]
        for name, data in results.items():
            row.append(data['estimated_elo'])
        for name, data in results.items():
            row.append(data['score'])
        writer.writerow(row)

    return {
        'average_elo': avg_elo,
        'results': results,
        'timestamp': datetime.now().isoformat(),
    }


if __name__ == "__main__":
    import argparse
    from ml.model import ChessNet, get_device

    parser = argparse.ArgumentParser(description="Chess Engine Elo Estimation")
    parser.add_argument("--checkpoint", type=str, default="ml/checkpoints/model_latest.pt")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--search", action="store_true", help="Use alpha-beta search")
    parser.add_argument("--time", type=float, default=2.0, help="Seconds per move (search mode)")
    parser.add_argument("--blocks", type=int, default=15)
    parser.add_argument("--channels", type=int, default=128)
    args = parser.parse_args()

    device = get_device()
    model = ChessNet(num_res_blocks=args.blocks, num_hidden=args.channels).to(device)

    if os.path.exists(args.checkpoint):
        model.load_state_dict(torch.load(args.checkpoint, map_location=device,
                                         weights_only=True))
        print(f"Loaded {args.checkpoint}")
    else:
        print("No checkpoint found, using random weights")

    model.eval()
    result = run_elo_estimation(model, device, num_games=args.games,
                                use_search=args.search, time_per_move=args.time)
    print(f"\nFinal Elo: {result['average_elo']}")
