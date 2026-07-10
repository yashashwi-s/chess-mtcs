"""
Stockfish Annotator — Generate high-quality training data by annotating
positions with Stockfish evaluations.

Stockfish provides much stronger labels than raw game outcomes:
  - Best move → stronger policy target than human moves
  - Centipawn evaluation → precise value target

This is "knowledge distillation" — transferring Stockfish's search knowledge
into our neural network.

Usage:
    # Annotate existing PGN data:
    python -m ml.stockfish_annotator --pgn data/all_games.pgn --output data/annotated.npz

    # Annotate with more depth (slower but better):
    python -m ml.stockfish_annotator --pgn data/all_games.pgn --output data/annotated.npz --depth 16

    # Only annotate N positions:
    python -m ml.stockfish_annotator --pgn data/all_games.pgn --output data/annotated.npz --max-positions 100000
"""
import os
import sys
import time
import argparse
import math

import chess
import chess.pgn
import chess.engine
import numpy as np

from ml.chess_logic import ChessGame


def find_stockfish():
    """Find Stockfish binary on the system."""
    import shutil
    paths = [
        shutil.which("stockfish"),
        "/opt/homebrew/bin/stockfish",
        "/usr/local/bin/stockfish",
        "/usr/bin/stockfish",
    ]
    for p in paths:
        if p and os.path.exists(p):
            return p
    return None


def annotate_pgn(pgn_path, output_path, stockfish_path=None,
                 depth=16, max_games=None, max_positions=None,
                 sample_rate=1.0, threads=1, hash_mb=128):
    """
    Parse PGN games and annotate positions with Stockfish.

    Args:
        pgn_path: Path to PGN file
        output_path: Path to save .npz output
        stockfish_path: Path to Stockfish binary (auto-detected if None)
        depth: Stockfish analysis depth (12-16 recommended)
        max_games: Max games to parse
        max_positions: Max positions to annotate
        sample_rate: Fraction of positions to annotate (1.0 = all)
        threads: Stockfish threads
        hash_mb: Stockfish hash table size in MB
    """
    if stockfish_path is None:
        stockfish_path = find_stockfish()
    if stockfish_path is None:
        print("ERROR: Stockfish not found! Install with: brew install stockfish")
        return

    print(f"Using Stockfish: {stockfish_path}")
    print(f"Analysis depth: {depth}")

    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    engine.configure({"Threads": threads, "Hash": hash_mb})

    states_list = []
    policies_list = []
    values_list = []
    games_parsed = 0
    positions_annotated = 0
    skipped = 0
    t0 = time.time()

    import random
    import signal

    def _save_progress():
        """Save whatever we have so far."""
        if not states_list:
            print("\n  No data to save.")
            return
        s = np.array(states_list)
        p = np.array(policies_list)
        v = np.array(values_list, dtype=np.float32)
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        np.savez_compressed(output_path, states=s, policies=p, values=v)
        print(f"\n  ✓ Saved {len(s)} positions to {output_path}")

    # Resume support: load existing data if output file exists
    if os.path.exists(output_path):
        existing = np.load(output_path)
        states_list = list(existing['states'])
        policies_list = list(existing['policies'])
        values_list = list(existing['values'])
        positions_annotated = len(states_list)
        print(f"  Resuming: loaded {positions_annotated} existing positions from {output_path}")

    try:
        with open(pgn_path, 'r', errors='replace') as f:
            while True:
                if max_games and games_parsed >= max_games:
                    break
                if max_positions and positions_annotated >= max_positions:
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
                    moves = list(game.mainline_moves())

                    for move_num, move in enumerate(moves):
                        if max_positions and positions_annotated >= max_positions:
                            break

                        # Skip some positions to sample diverse set
                        if sample_rate < 1.0 and random.random() > sample_rate:
                            board.push(move)
                            continue

                        cg = ChessGame(board=board.copy())
                        state = cg.get_state_tensor()

                        # Get Stockfish multi-PV evaluation (top 3 moves)
                        try:
                            result_infos = engine.analyse(
                                board, chess.engine.Limit(depth=depth), multipv=3)
                            if not isinstance(result_infos, list):
                                result_infos = [result_infos]
                        except Exception:
                            board.push(move)
                            continue

                        # Best move for fallback
                        sf_move = result_infos[0].get('pv', [None])[0]
                        if sf_move is None or sf_move not in board.legal_moves:
                            sf_move = move

                        # Build soft policy from multi-PV
                        policy = np.zeros(4096, dtype=np.float32)
                        best_score_info = result_infos[0].get('score')
                        best_cp = 0
                        if best_score_info:
                            pov = best_score_info.white()
                            best_cp = pov.score(mate_score=10000) or 0

                        for pv_info in result_infos:
                            pv_move = pv_info.get('pv', [None])[0]
                            if pv_move and pv_move in board.legal_moves:
                                pv_score_info = pv_info.get('score')
                                if pv_score_info:
                                    pov = pv_score_info.white()
                                    cp = pov.score(mate_score=10000) or 0
                                    # Exponential decay by centipawn gap from best
                                    weight = math.exp(-abs(cp - best_cp) / 200.0)
                                else:
                                    weight = 0.5
                                idx = cg.encode_move(pv_move)
                                policy[idx] = weight

                        if policy.sum() > 0:
                            policy /= policy.sum()
                        else:
                            # Fallback to one-hot on best move
                            policy[cg.encode_move(sf_move)] = 1.0

                        # Extract evaluation for value (from best PV)
                        score = result_infos[0].get("score")
                        if score is not None:
                            pov_score = score.white()
                            if pov_score.is_mate():
                                mate_in = pov_score.mate()
                                if mate_in is not None:
                                    value = 1.0 if mate_in > 0 else -1.0
                                else:
                                    value = 0.0
                            else:
                                cp = pov_score.score()
                                if cp is not None:
                                    value = 2.0 / (1.0 + math.exp(-cp / 300.0)) - 1.0
                                else:
                                    value = 0.0
                            if board.turn == chess.BLACK:
                                value = -value
                        else:
                            value = outcome if board.turn == chess.WHITE else -outcome

                        states_list.append(state)
                        policies_list.append(policy)
                        values_list.append(value)
                        positions_annotated += 1

                        if positions_annotated % 5 == 0:
                            elapsed = time.time() - t0
                            rate = positions_annotated / max(elapsed, 0.1)
                            print(f"\r  Game {games_parsed+1} | {positions_annotated} positions | {rate:.1f} pos/s", end="", flush=True)

                        board.push(move)

                except Exception as e:
                    skipped += 1
                    continue

                games_parsed += 1
                if games_parsed % 10 == 0:
                    elapsed = time.time() - t0
                    rate = positions_annotated / max(elapsed, 0.1)
                    print(f"\r  {games_parsed} games, {positions_annotated} positions "
                          f"({rate:.1f} pos/s, {skipped} skipped)          ", flush=True)

                # Auto-save every 200 games
                if games_parsed % 200 == 0:
                    _save_progress()

    except KeyboardInterrupt:
        print("\n\n  ⚠ Interrupted! Saving progress...")
        _save_progress()
        try:
            engine.quit()
        except Exception:
            pass
        return

    engine.quit()

    elapsed = time.time() - t0
    print(f"\nDone: {games_parsed} games, {positions_annotated} positions "
          f"in {elapsed:.1f}s (skipped {skipped})")

    if not states_list:
        print("ERROR: No positions annotated!")
        return

    states = np.array(states_list)
    policies = np.array(policies_list)
    values = np.array(values_list, dtype=np.float32)

    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    np.savez_compressed(output_path, states=states, policies=policies, values=values)
    print(f"Saved {len(states)} annotated positions to {output_path}")
    print(f"  States shape: {states.shape}")
    print(f"  File size: {os.path.getsize(output_path) / 1e6:.1f} MB")


def main():
    parser = argparse.ArgumentParser(description="Annotate chess positions with Stockfish")
    parser.add_argument("--pgn", type=str, default=None, help="Path to PGN file")
    parser.add_argument("--pgn-dir", type=str, default=None,
                        help="Directory containing PGN files to annotate")
    parser.add_argument("--output", type=str, default="data/annotated.npz",
                        help="Output .npz file path")
    parser.add_argument("--stockfish", type=str, default=None,
                        help="Path to Stockfish binary (auto-detected)")
    parser.add_argument("--depth", type=int, default=16,
                        help="Stockfish analysis depth (12-16 recommended)")
    parser.add_argument("--max-games", type=int, default=None,
                        help="Max games to parse")
    parser.add_argument("--max-positions", type=int, default=None,
                        help="Max positions to annotate")
    parser.add_argument("--sample-rate", type=float, default=0.5,
                        help="Fraction of positions to annotate (0.5 = every other)")
    parser.add_argument("--threads", type=int, default=4,
                        help="Stockfish threads")
    parser.add_argument("--hash", type=int, default=256,
                        help="Stockfish hash table size (MB)")
    args = parser.parse_args()

    if args.pgn_dir:
        # Process all PGN files in the directory
        import glob
        pgn_files = sorted(glob.glob(os.path.join(args.pgn_dir, '*.pgn')))
        if not pgn_files:
            print(f"ERROR: No .pgn files found in {args.pgn_dir}")
            return
        print(f"Found {len(pgn_files)} PGN files in {args.pgn_dir}")
        for i, pgn_file in enumerate(pgn_files, 1):
            print(f"\n{'='*60}")
            print(f"  [{i}/{len(pgn_files)}] Processing: {os.path.basename(pgn_file)}")
            print(f"{'='*60}")
            annotate_pgn(
                pgn_path=pgn_file,
                output_path=args.output,
                stockfish_path=args.stockfish,
                depth=args.depth,
                max_games=args.max_games,
                max_positions=args.max_positions,
                sample_rate=args.sample_rate,
                threads=args.threads,
                hash_mb=args.hash,
            )
    elif args.pgn:
        annotate_pgn(
            pgn_path=args.pgn,
            output_path=args.output,
            stockfish_path=args.stockfish,
            depth=args.depth,
            max_games=args.max_games,
            max_positions=args.max_positions,
            sample_rate=args.sample_rate,
            threads=args.threads,
            hash_mb=args.hash,
        )
    else:
        print("ERROR: Provide --pgn or --pgn-dir")
        return


if __name__ == "__main__":
    main()
