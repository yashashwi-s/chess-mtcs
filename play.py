#!/usr/bin/env python3
"""
Play against the chess engine in the terminal or launch the web UI.

Usage:
    # Terminal play:
    python play.py

    # Launch web UI:
    python play.py --web

    # Use a specific checkpoint:
    python play.py --checkpoint ml/checkpoints/model_best_elo.pt
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import chess
import torch

from ml.model import ChessNet, get_inference_device
from ml.alpha_beta import AlphaBetaSearch
from ml.chess_logic import ChessGame


def terminal_play(checkpoint_path, blocks=15, channels=128, time_per_move=3.0):
    """Play against the engine in the terminal."""
    device = get_inference_device()
    model = ChessNet(num_res_blocks=blocks, num_hidden=channels).to(device)

    if os.path.exists(checkpoint_path):
        try:
            model.load_state_dict(torch.load(checkpoint_path, map_location=device,
                                             weights_only=True))
            print(f"✓ Loaded {checkpoint_path}")
        except RuntimeError:
            print(f"⚠ Checkpoint incompatible (architecture changed), using random weights")
    else:
        print(f"⚠ No checkpoint at {checkpoint_path}, using random weights")

    model.eval()
    search = AlphaBetaSearch(model, device, max_time=time_per_move)

    board = chess.Board()

    print("\n" + "═" * 50)
    print("  Nexus Chess — Terminal Play")
    print("  Type moves in UCI format (e.g., e2e4)")
    print("  Commands: 'quit', 'undo', 'fen', 'eval'")
    print("═" * 50 + "\n")

    # Choose color
    color = input("Play as (w)hite or (b)lack? [w]: ").strip().lower()
    player_is_white = color != 'b'

    if not player_is_white:
        # Engine plays first
        print("\nEngine is thinking...")
        info = search.search(board)
        board.push(info.best_move)
        print(f"Engine plays: {info.best_move.uci()} "
              f"(depth {info.depth}, eval {info.score:.3f})")

    while not board.is_game_over():
        print(f"\n{board}\n")
        print(f"FEN: {board.fen()}")
        print(f"Turn: {'White' if board.turn == chess.WHITE else 'Black'}")

        if (board.turn == chess.WHITE) == player_is_white:
            # Player's turn
            while True:
                move_str = input("Your move: ").strip()
                if move_str == 'quit':
                    print("Goodbye!")
                    return
                if move_str == 'undo':
                    if len(board.move_stack) >= 2:
                        board.pop()
                        board.pop()
                        print("Undone 2 moves")
                    break
                if move_str == 'fen':
                    print(board.fen())
                    continue
                if move_str == 'eval':
                    info = search.get_eval_for_display(board)
                    print(f"Eval: {info['score_cp']/100:.2f} "
                          f"(depth {info['depth']}, best: {info['best_move']})")
                    continue
                try:
                    move = chess.Move.from_uci(move_str)
                    if move in board.legal_moves:
                        board.push(move)
                        break
                    else:
                        print("Illegal move! Legal moves:", 
                              [m.uci() for m in board.legal_moves])
                except Exception:
                    print("Invalid format. Use UCI (e.g., e2e4)")
        else:
            # Engine's turn
            print("Engine is thinking...")
            info = search.search(board)
            print(f"Engine plays: {info.best_move.uci()} "
                  f"(depth {info.depth}, eval {info.score:.3f}, "
                  f"{info.nodes} nodes, {info.time_ms}ms)")
            board.push(info.best_move)

    print(f"\n{board}\n")
    print(f"Game Over: {board.result()}")
    outcome = board.outcome()
    if outcome:
        if outcome.winner is None:
            print("Draw!")
        elif outcome.winner == chess.WHITE:
            print("White wins!")
        else:
            print("Black wins!")


def main():
    parser = argparse.ArgumentParser(description="Play against Nexus Chess engine")
    parser.add_argument("--web", action="store_true",
                        help="Launch web UI instead of terminal")
    parser.add_argument("--checkpoint", type=str,
                        default="ml/checkpoints/model_latest.pt")
    parser.add_argument("--blocks", type=int, default=15)
    parser.add_argument("--channels", type=int, default=128)
    parser.add_argument("--time", type=float, default=3.0,
                        help="Seconds per move")
    parser.add_argument("--port", type=int, default=8080,
                        help="Web UI port")
    args = parser.parse_args()

    if args.web:
        # Launch web server
        from web.server import main as web_main
        sys.argv = ['web/server.py',
                     '--checkpoint', args.checkpoint,
                     '--blocks', str(args.blocks),
                     '--channels', str(args.channels),
                     '--port', str(args.port)]
        web_main()
    else:
        terminal_play(args.checkpoint, args.blocks, args.channels, args.time)


if __name__ == "__main__":
    main()
