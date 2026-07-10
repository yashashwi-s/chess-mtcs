#!/usr/bin/env python3
"""
UCI Engine — Makes our chess engine compatible with chess GUIs and cutechess-cli.

The Universal Chess Interface (UCI) is the standard protocol for chess engines.
This wrapper handles all UCI communication and delegates move selection to our
neural network + alpha-beta search.

Usage:
    # Interactive (pipe to a chess GUI):
    python uci_engine.py

    # With specific checkpoint:
    python uci_engine.py --checkpoint ml/checkpoints/model_best_elo.pt

    # Test:
    echo -e "uci\\nisready\\nposition startpos\\ngo depth 4\\nquit" | python uci_engine.py
"""
import sys
import os
import argparse

import chess
import torch

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ml.model import ChessNet, get_device
from ml.alpha_beta import AlphaBetaSearch

ENGINE_NAME = "Nexus Chess"
ENGINE_AUTHOR = "Yashashwi Singhania"


def main():
    parser = argparse.ArgumentParser(description="UCI Chess Engine")
    parser.add_argument("--checkpoint", type=str,
                        default="ml/checkpoints/model_latest.pt")
    parser.add_argument("--blocks", type=int, default=15)
    parser.add_argument("--channels", type=int, default=128)
    args = parser.parse_args()

    # Load model
    device = get_device()
    model = ChessNet(num_res_blocks=args.blocks,
                     num_hidden=args.channels).to(device)

    if os.path.exists(args.checkpoint):
        try:
            model.load_state_dict(torch.load(args.checkpoint, map_location=device,
                                             weights_only=True))
        except RuntimeError:
            # Incompatible checkpoint (architecture changed) — use random weights
            pass

    model.eval()
    search_engine = AlphaBetaSearch(model, device, max_time=5.0)
    board = chess.Board()

    def send(msg):
        """Send a message to the GUI."""
        print(msg, flush=True)

    while True:
        try:
            line = input()
        except EOFError:
            break

        line = line.strip()
        if not line:
            continue

        tokens = line.split()
        cmd = tokens[0]

        if cmd == "uci":
            send(f"id name {ENGINE_NAME}")
            send(f"id author {ENGINE_AUTHOR}")
            send("option name MoveTime type spin default 5000 min 100 max 60000")
            send("option name MaxDepth type spin default 64 min 1 max 100")
            send("uciok")

        elif cmd == "isready":
            send("readyok")

        elif cmd == "ucinewgame":
            board = chess.Board()
            search_engine.tt.clear()
            search_engine._policy_cache.clear()

        elif cmd == "position":
            if tokens[1] == "startpos":
                board = chess.Board()
                if len(tokens) > 3 and tokens[2] == "moves":
                    for move_str in tokens[3:]:
                        board.push_uci(move_str)
            elif tokens[1] == "fen":
                # Find where "moves" starts
                moves_idx = None
                for i, t in enumerate(tokens):
                    if t == "moves":
                        moves_idx = i
                        break
                if moves_idx:
                    fen = " ".join(tokens[2:moves_idx])
                    board = chess.Board(fen)
                    for move_str in tokens[moves_idx + 1:]:
                        board.push_uci(move_str)
                else:
                    fen = " ".join(tokens[2:])
                    board = chess.Board(fen)

        elif cmd == "go":
            # Parse time controls
            max_depth = 64
            time_limit = 5.0

            i = 1
            wtime = None
            btime = None
            winc = 0
            binc = 0
            movetime = None

            while i < len(tokens):
                if tokens[i] == "depth" and i + 1 < len(tokens):
                    max_depth = int(tokens[i + 1])
                    time_limit = 300.0  # No time limit for fixed depth
                    i += 2
                elif tokens[i] == "movetime" and i + 1 < len(tokens):
                    movetime = int(tokens[i + 1])
                    time_limit = movetime / 1000.0
                    i += 2
                elif tokens[i] == "wtime" and i + 1 < len(tokens):
                    wtime = int(tokens[i + 1])
                    i += 2
                elif tokens[i] == "btime" and i + 1 < len(tokens):
                    btime = int(tokens[i + 1])
                    i += 2
                elif tokens[i] == "winc" and i + 1 < len(tokens):
                    winc = int(tokens[i + 1])
                    i += 2
                elif tokens[i] == "binc" and i + 1 < len(tokens):
                    binc = int(tokens[i + 1])
                    i += 2
                elif tokens[i] == "infinite":
                    time_limit = 300.0
                    i += 1
                else:
                    i += 1

            # Time management
            if movetime is not None:
                time_limit = movetime / 1000.0
            elif wtime is not None or btime is not None:
                if board.turn == chess.WHITE and wtime:
                    time_limit = min(wtime / 20000.0 + winc / 1000.0, wtime / 5000.0)
                elif board.turn == chess.BLACK and btime:
                    time_limit = min(btime / 20000.0 + binc / 1000.0, btime / 5000.0)
                time_limit = max(time_limit, 0.1)

            # Search
            info = search_engine.search(board, max_depth=max_depth,
                                        time_limit=time_limit)

            # Report info
            score_cp = int(info.score * 300)
            send(f"info depth {info.depth} score cp {score_cp} "
                 f"nodes {info.nodes} time {info.time_ms} "
                 f"pv {info.best_move.uci() if info.best_move else '(none)'}")

            if info.best_move:
                send(f"bestmove {info.best_move.uci()}")
            else:
                # Emergency fallback
                legal = list(board.legal_moves)
                if legal:
                    send(f"bestmove {legal[0].uci()}")
                else:
                    send("bestmove 0000")

        elif cmd == "quit":
            break

        elif cmd == "stop":
            # If search is running, it would be stopped
            pass

        elif cmd == "setoption":
            # Handle options
            pass


if __name__ == "__main__":
    main()
