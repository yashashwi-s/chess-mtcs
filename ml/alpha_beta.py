"""
Alpha-Beta Search with Neural Network Evaluation.

Combines classical alpha-beta pruning with neural network evaluation:
  - Iterative deepening with aspiration windows
  - Move ordering guided by policy head + killer heuristic
  - Null-move pruning for strong positions
  - Late move reductions for quiet moves
  - Quiescence search for captures at leaf nodes
  - Transposition table for avoiding re-evaluation
  - Combined policy+value forward pass (single inference)
  - Neural net value head as leaf evaluation function

This can add 200-400 Elo over raw policy-only play.
"""
import time
import math
import chess
import chess.polyglot
import numpy as np
import torch
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

from ml.chess_logic import ChessGame


@dataclass
class SearchInfo:
    """Information about the search progress."""
    depth: int = 0
    nodes: int = 0
    best_move: Optional[chess.Move] = None
    score: float = 0.0
    pv: list = None  # Principal variation
    time_ms: int = 0

    def __post_init__(self):
        if self.pv is None:
            self.pv = []


class TranspositionEntry:
    """Entry in the transposition table."""
    __slots__ = ['key', 'depth', 'score', 'flag', 'best_move']
    EXACT = 0
    LOWER = 1
    UPPER = 2

    def __init__(self, key, depth, score, flag, best_move=None):
        self.key = key
        self.depth = depth
        self.score = score
        self.flag = flag
        self.best_move = best_move


class AlphaBetaSearch:
    """
    Neural-guided alpha-beta search engine.

    Args:
        model: Trained ChessNet
        device: torch device
        max_time: Maximum seconds per move (default: 5)
    """

    def __init__(self, model, device, max_time=5.0):
        self.model = model
        self.device = device
        self.max_time = max_time
        self.tt = {}  # Transposition table
        self.tt_max_size = 500_000
        self.nodes = 0
        self.start_time = 0
        self.stop_search = False

        # --- LRU caches (OrderedDict) for policy and value from NN ---
        self._policy_cache = OrderedDict()  # hash -> policy numpy array
        self._value_cache = OrderedDict()   # hash -> float value
        self._CACHE_MAX = 20_000

        # --- Killer move table: depth -> [move1, move2] ---
        self.killers = {}

    def search(self, board: chess.Board, max_depth=64, time_limit=None) -> SearchInfo:
        """
        Run iterative deepening alpha-beta search with aspiration windows.

        Returns SearchInfo with the best move and evaluation.
        """
        if time_limit is not None:
            self.max_time = time_limit

        self.nodes = 0
        self.stop_search = False
        self.start_time = time.time()
        self._policy_cache.clear()
        self._value_cache.clear()
        self.killers.clear()

        best_info = SearchInfo()
        prev_best_move = None
        prev_score = None

        # Iterative deepening with aspiration windows
        for depth in range(1, max_depth + 1):
            if self.stop_search:
                break

            info = SearchInfo(depth=depth)

            # --- Aspiration windows (optimization E) ---
            if depth >= 3 and prev_score is not None:
                window = 0.05
                alpha_w = prev_score - window
                beta_w = prev_score + window
                score = self._alpha_beta(
                    board, depth, alpha_w, beta_w, info, is_root=True
                )
                # Re-search with full window if aspiration failed
                if not self.stop_search and (score <= alpha_w or score >= beta_w):
                    score = self._alpha_beta(
                        board, depth, -100.0, 100.0, info, is_root=True
                    )
            else:
                score = self._alpha_beta(
                    board, depth, -100.0, 100.0, info, is_root=True
                )

            if self.stop_search and depth > 1:
                # Use result from previous completed depth
                break

            info.score = score
            info.time_ms = int((time.time() - self.start_time) * 1000)
            info.nodes = self.nodes

            best_info = info
            prev_best_move = info.best_move
            prev_score = score

            # Print UCI-style info
            elapsed = time.time() - self.start_time
            nps = int(self.nodes / max(elapsed, 0.001))

            # Check time
            if elapsed > self.max_time * 0.6:
                break

        if best_info.best_move is None and prev_best_move:
            best_info.best_move = prev_best_move

        # Last resort: pick any legal move
        if best_info.best_move is None:
            legal = list(board.legal_moves)
            if legal:
                best_info.best_move = legal[0]

        return best_info

    def _alpha_beta(self, board: chess.Board, depth: int, alpha: float, beta: float,
                    info: SearchInfo, is_root=False) -> float:
        """Recursive alpha-beta with TT, null-move, LMR, killers, and quiescence."""
        self.nodes += 1

        # Time check every 1024 nodes
        if self.nodes & 1023 == 0:
            if time.time() - self.start_time > self.max_time:
                self.stop_search = True
                return 0.0

        if self.stop_search:
            return 0.0

        # Terminal positions
        if board.is_game_over():
            result = board.result()
            if result == '1-0':
                return 1.0 if board.turn == chess.WHITE else -1.0
            elif result == '0-1':
                return -1.0 if board.turn == chess.WHITE else 1.0
            return 0.0

        # Transposition table lookup
        board_hash = chess.polyglot.zobrist_hash(board)
        tt_entry = self.tt.get(board_hash)
        if tt_entry and tt_entry.key == board_hash and tt_entry.depth >= depth:
            if tt_entry.flag == TranspositionEntry.EXACT:
                if is_root:
                    info.best_move = tt_entry.best_move
                return tt_entry.score
            elif tt_entry.flag == TranspositionEntry.LOWER:
                alpha = max(alpha, tt_entry.score)
            elif tt_entry.flag == TranspositionEntry.UPPER:
                beta = min(beta, tt_entry.score)
            if alpha >= beta:
                if is_root and tt_entry.best_move:
                    info.best_move = tt_entry.best_move
                return tt_entry.score

        # Leaf node: use quiescence search (reduced depth cap: 2)
        if depth <= 0:
            return self._quiescence(board, alpha, beta, max_depth=2)

        # --- Null-move pruning (optimization C) ---
        # If we're not in check, try passing; if opponent still can't beat beta
        # with a free move, this position is so good we can prune.
        if depth >= 3 and not board.is_check() and not is_root:
            R = 2 + (1 if depth >= 6 else 0)  # adaptive reduction
            board.push(chess.Move.null())
            null_score = -self._alpha_beta(board, depth - 1 - R, -beta, -beta + 0.001, info)
            board.pop()
            if self.stop_search:
                return 0.0
            if null_score >= beta:
                return beta  # Null-move cutoff

        # Get move ordering from policy head (also caches value for _evaluate)
        ordered_moves = self._get_ordered_moves(board, tt_entry, depth)

        best_score = -100.0
        best_move = None
        tt_flag = TranspositionEntry.UPPER

        for i, move in enumerate(ordered_moves):
            is_capture = board.is_capture(move)
            gives_check = board.gives_check(move)
            board.push(move)

            # --- Late move reductions (optimization D) ---
            # Moves ordered late that are quiet (not captures, not checks)
            # are probably bad. Search them at reduced depth first.
            if (i >= 4 and depth >= 3
                    and not gives_check
                    and not is_capture):
                reduction = 1 + (1 if i >= 8 else 0)
                score = -self._alpha_beta(board, depth - 1 - reduction, -beta, -alpha, info)
                if score <= alpha:
                    board.pop()
                    continue  # Reduced search confirmed it's bad
                # Fall through to full-depth re-search below
            # Full-depth search
            score = -self._alpha_beta(board, depth - 1, -beta, -alpha, info)
            board.pop()

            if self.stop_search:
                return 0.0

            if score > best_score:
                best_score = score
                best_move = move
                if is_root:
                    info.best_move = move

            if score > alpha:
                alpha = score
                tt_flag = TranspositionEntry.EXACT

            if alpha >= beta:
                tt_flag = TranspositionEntry.LOWER
                # --- Killer move heuristic (optimization F) ---
                # Non-capture moves that cause beta cutoffs are "killers"
                if not board.is_capture(move):
                    killers = self.killers.setdefault(depth, [None, None])
                    if move != killers[0]:
                        killers[1] = killers[0]
                        killers[0] = move
                break

        # Store in transposition table
        if len(self.tt) < self.tt_max_size:
            self.tt[board_hash] = TranspositionEntry(
                board_hash, depth, best_score, tt_flag, best_move
            )

        return best_score

    def _quiescence(self, board: chess.Board, alpha: float, beta: float,
                    max_depth: int = 2) -> float:
        """Quiescence search — only explore captures to avoid horizon effect."""
        self.nodes += 1

        # Stand-pat: evaluate current position
        stand_pat = self._evaluate(board)

        if max_depth <= 0:
            return stand_pat

        if stand_pat >= beta:
            return beta

        if stand_pat > alpha:
            alpha = stand_pat

        # Only search captures
        captures = [m for m in board.legal_moves if board.is_capture(m)]

        # Order captures by MVV-LVA (Most Valuable Victim - Least Valuable Attacker)
        captures.sort(key=lambda m: self._mvv_lva(board, m), reverse=True)

        for move in captures:
            board.push(move)
            score = -self._quiescence(board, -beta, -alpha, max_depth - 1)
            board.pop()

            if score >= beta:
                return beta
            if score > alpha:
                alpha = score

        return alpha

    def _mvv_lva(self, board: chess.Board, move: chess.Move) -> int:
        """Most Valuable Victim - Least Valuable Attacker heuristic."""
        piece_values = {
            chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
            chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0
        }
        victim = board.piece_at(move.to_square)
        attacker = board.piece_at(move.from_square)
        victim_val = piece_values.get(victim.piece_type, 0) if victim else 0
        attacker_val = piece_values.get(attacker.piece_type, 0) if attacker else 0
        return victim_val * 10 - attacker_val

    # --- Combined policy + value forward pass (optimization A) ---
    @torch.inference_mode()
    def _get_policy_and_value(self, board: chess.Board):
        """Single forward pass returning (policy_np, value_float).

        Results are cached in LRU OrderedDicts so that _evaluate() and
        _get_policy() never duplicate inference.
        """
        board_hash = chess.polyglot.zobrist_hash(board)

        # Check if both are already cached
        cached_policy = self._policy_cache.get(board_hash)
        cached_value = self._value_cache.get(board_hash)
        if cached_policy is not None and cached_value is not None:
            self._policy_cache.move_to_end(board_hash)
            self._value_cache.move_to_end(board_hash)
            return cached_policy, cached_value

        # Single forward pass
        game = ChessGame(board=board)
        state = game.get_state_tensor()
        t = torch.from_numpy(state).unsqueeze(0).to(self.device)
        policy_logits, value = self.model(t)

        policy = torch.softmax(policy_logits, dim=1).cpu().numpy().flatten()
        v = value.cpu().item()

        # Store in LRU caches
        self._policy_cache[board_hash] = policy
        self._value_cache[board_hash] = v
        if len(self._policy_cache) > self._CACHE_MAX:
            self._policy_cache.popitem(last=False)
        if len(self._value_cache) > self._CACHE_MAX:
            self._value_cache.popitem(last=False)

        return policy, v

    @torch.inference_mode()
    def _evaluate(self, board: chess.Board) -> float:
        """Evaluate a position using the neural network value head.

        Checks the value cache first; if missing, runs a combined
        forward pass so the policy is also cached for move ordering.
        """
        if board.is_game_over():
            result = board.result()
            if result == '1-0':
                return 1.0 if board.turn == chess.WHITE else -1.0
            elif result == '0-1':
                return -1.0 if board.turn == chess.WHITE else 1.0
            return 0.0

        # Use cached value if available
        board_hash = chess.polyglot.zobrist_hash(board)
        cached = self._value_cache.get(board_hash)
        if cached is not None:
            self._value_cache.move_to_end(board_hash)
            return cached

        # Combined forward pass populates both caches
        _, v = self._get_policy_and_value(board)
        return v

    @torch.inference_mode()
    def _get_policy(self, board: chess.Board) -> np.ndarray:
        """Get policy distribution from neural network.

        Checks the policy cache first; if missing, runs a combined
        forward pass so the value is also cached for evaluation.
        """
        board_hash = chess.polyglot.zobrist_hash(board)
        cached = self._policy_cache.get(board_hash)
        if cached is not None:
            self._policy_cache.move_to_end(board_hash)
            return cached

        # Combined forward pass populates both caches
        policy, _ = self._get_policy_and_value(board)
        return policy

    def _get_ordered_moves(self, board: chess.Board,
                           tt_entry: Optional[TranspositionEntry] = None,
                           depth: int = 0) -> list:
        """Order moves by TT > killers > captures > policy prior for better pruning."""
        game = ChessGame(board=board)
        policy = self._get_policy(board)
        legal_moves = list(board.legal_moves)

        # Fetch killer moves for this depth
        depth_killers = self.killers.get(depth, [None, None])

        # Score each move
        scored = []
        for i, move in enumerate(legal_moves):
            score = 0.0
            # TT move gets highest priority
            if tt_entry and tt_entry.best_move == move:
                score = 10000.0
            else:
                # Policy prior
                idx = game.encode_move(move)
                score = policy[idx] * 100.0
                # Captures bonus
                if board.is_capture(move):
                    score += 50.0 + self._mvv_lva(board, move)
                # Checks bonus
                if board.gives_check(move):
                    score += 30.0
                # Promotions
                if move.promotion:
                    score += 80.0
                # --- Killer move bonus (optimization F) ---
                if move == depth_killers[0]:
                    score += 45.0  # just below captures
                elif move == depth_killers[1]:
                    score += 40.0

            scored.append((score, i, move))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for _, _, m in scored]

    def get_eval_for_display(self, board: chess.Board) -> dict:
        """Get evaluation info for display (eval bar, etc.)."""
        info = self.search(board, max_depth=8, time_limit=2.0)
        # Convert to centipawns-like scale for display
        raw_score = info.score
        # Clamp and scale to roughly centipawn range
        cp = int(raw_score * 300)  # Rough conversion
        return {
            'score_cp': cp,
            'score_raw': raw_score,
            'best_move': info.best_move.uci() if info.best_move else None,
            'depth': info.depth,
            'nodes': info.nodes,
            'time_ms': info.time_ms,
        }
