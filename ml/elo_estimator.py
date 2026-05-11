"""
Elo Estimator — plays the trained model against baseline opponents
and estimates its Elo rating.
"""
import os
import csv
import time
import random
import chess
import numpy as np
import torch
from datetime import datetime

from ml.chess_logic import ChessGame
from ml.mcts_py import PythonMCTS


# ─── Baseline Opponents ─── #

class RandomPlayer:
    """Plays a uniformly random legal move."""
    name = "Random"
    estimated_elo = 100

    def choose_move(self, board: chess.Board):
        legal = list(board.legal_moves)
        return random.choice(legal) if legal else None


class HeuristicPlayer:
    """
    Material + piece-square table heuristic with 1-ply lookahead.
    Roughly ~600 Elo.
    """
    name = "Heuristic"
    estimated_elo = 600

    PIECE_VALUES = {
        chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
        chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0,
    }

    # Simplified piece-square tables (from White's perspective)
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
            # Add piece-square bonus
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


# ─── AlphaZero Player (wraps MCTS) ─── #

class AlphaZeroPlayer:
    name = "AlphaZero"

    def __init__(self, model, device, simulations=50):
        self.mcts = PythonMCTS(model, device)
        self.simulations = simulations

    def choose_move(self, board: chess.Board):
        game = ChessGame(board=board.copy())
        move, _ = self.mcts.search(game, num_simulations=self.simulations, temperature=0.1)
        return move


# ─── Elo Calculation ─── #

def estimate_elo(wins, draws, losses, opponent_elo):
    """Estimate Elo from match results against a known-Elo opponent."""
    total = wins + draws + losses
    if total == 0:
        return opponent_elo
    score = (wins + 0.5 * draws) / total
    if score <= 0:
        return opponent_elo - 400
    if score >= 1:
        return opponent_elo + 400
    import math
    elo_diff = -400 * math.log10(1.0 / score - 1.0)
    return opponent_elo + elo_diff


def play_match(player_white, player_black, max_moves=200):
    """
    Play a single game between two players.
    Returns: 1.0 (white wins), -1.0 (black wins), 0.0 (draw)
    """
    board = chess.Board()
    for _ in range(max_moves):
        if board.is_game_over():
            break
        if board.turn == chess.WHITE:
            move = player_white.choose_move(board)
        else:
            move = player_black.choose_move(board)

        if move is None or move not in board.legal_moves:
            # Illegal move or no move = forfeit
            return -1.0 if board.turn == chess.WHITE else 1.0

        board.push(move)

    result = board.result()
    if result == '1-0':
        return 1.0
    elif result == '0-1':
        return -1.0
    return 0.0


def run_elo_estimation(model, device, num_games=30, simulations=50,
                       checkpoint_dir="ml/checkpoints"):
    """
    Run Elo estimation against multiple opponents.
    Returns dict with results and estimated Elo.
    """
    az_player = AlphaZeroPlayer(model, device, simulations=simulations)
    opponents = [RandomPlayer(), HeuristicPlayer()]

    results = {}
    overall_elo = 0.0

    for opponent in opponents:
        wins, draws, losses = 0, 0, 0
        games_per_side = num_games // 2

        print(f"  Testing vs {opponent.name} ({opponent.estimated_elo} Elo) ...")

        # Play as White
        for i in range(games_per_side):
            result = play_match(az_player, opponent)
            if result == 1.0:
                wins += 1
            elif result == 0.0:
                draws += 1
            else:
                losses += 1

        # Play as Black
        for i in range(games_per_side):
            result = play_match(opponent, az_player)
            if result == -1.0:  # AlphaZero (Black) wins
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
        overall_elo += elo
        print(f"    vs {opponent.name}: {wins}W/{draws}D/{losses}L → Est. Elo: {round(elo)}")

    avg_elo = round(overall_elo / len(opponents))
    print(f"  ═══ Average Estimated Elo: {avg_elo} ═══")

    # Log to CSV
    os.makedirs(checkpoint_dir, exist_ok=True)
    log_path = os.path.join(checkpoint_dir, "elo_log.csv")
    write_header = not os.path.exists(log_path)
    with open(log_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(['timestamp', 'avg_elo', 'vs_random_elo', 'vs_random_score',
                             'vs_heuristic_elo', 'vs_heuristic_score'])
        writer.writerow([
            datetime.now().isoformat(),
            avg_elo,
            results.get('Random', {}).get('estimated_elo', ''),
            results.get('Random', {}).get('score', ''),
            results.get('Heuristic', {}).get('estimated_elo', ''),
            results.get('Heuristic', {}).get('score', ''),
        ])

    return {
        'average_elo': avg_elo,
        'results': results,
        'timestamp': datetime.now().isoformat(),
    }


if __name__ == "__main__":
    from ml.model import AlphaZeroNet, get_device

    device = get_device()
    model = AlphaZeroNet().to(device)

    # Try to load latest checkpoint
    ckpt_path = "ml/checkpoints/model_latest.pt"
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"Loaded model from {ckpt_path}")
    else:
        print("No checkpoint found, using random weights")

    model.eval()
    result = run_elo_estimation(model, device, num_games=20, simulations=30)
    print(f"\nFinal Elo: {result['average_elo']}")
