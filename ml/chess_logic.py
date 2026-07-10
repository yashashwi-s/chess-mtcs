"""
Chess board representation and move encoding for neural network input.

Board Tensor: 22 planes × 8 × 8
  Planes 0-5:   White pieces (P, N, B, R, Q, K)
  Planes 6-11:  Black pieces (p, n, b, r, q, k)
  Plane 12:     Active player (1.0 if White to move)
  Plane 13:     White castling rights (corners marked)
  Plane 14:     Black castling rights (corners marked)
  Plane 15:     En passant target square
  Plane 16:     Halfmove clock (normalized 0-1, for 50-move rule)
  Plane 17:     Fullmove number (normalized, log-scaled)
  Plane 18-19:  White/Black attacked squares
  Plane 20:     White king zone (3×3 around king)
  Plane 21:     Black king zone (3×3 around king)

Move Encoding: from_square × 64 + to_square = 4096 possible moves
"""
import math
from collections import OrderedDict

import chess
import chess.polyglot
import numpy as np

NUM_PLANES = 22

# Module-level tensor cache: Zobrist hash -> tensor (LRU, capped at 1024)
_tensor_cache = OrderedDict()
_TENSOR_CACHE_MAX = 1024


class ChessGame:
    """Wraps a python-chess Board with tensor encoding for neural net input."""

    def __init__(self, board=None):
        self.board = board if board else chess.Board()

    def get_state_tensor(self):
        """Encode the board as a (22, 8, 8) float32 tensor.

        Uses Zobrist-hash LRU cache and bulk piece-attack maps
        to avoid the expensive per-square is_attacked_by() loop.
        """
        # --- Cache lookup ---
        board_hash = chess.polyglot.zobrist_hash(self.board)
        if board_hash in _tensor_cache:
            # Move to end (most-recently used) and return a copy
            _tensor_cache.move_to_end(board_hash)
            return _tensor_cache[board_hash].copy()

        tensor = np.zeros((NUM_PLANES, 8, 8), dtype=np.float32)

        # Planes 0-11: Piece positions
        for square, piece in self.board.piece_map().items():
            r, c = divmod(square, 8)
            plane = piece.piece_type - 1  # 0..5
            if piece.color == chess.BLACK:
                plane += 6
            tensor[plane, r, c] = 1.0

        # Plane 12: Turn
        if self.board.turn == chess.WHITE:
            tensor[12, :, :] = 1.0

        # Planes 13-14: Castling rights
        if self.board.has_queenside_castling_rights(chess.WHITE):
            tensor[13, 0, 0] = 1.0
        if self.board.has_kingside_castling_rights(chess.WHITE):
            tensor[13, 0, 7] = 1.0
        if self.board.has_queenside_castling_rights(chess.BLACK):
            tensor[14, 7, 0] = 1.0
        if self.board.has_kingside_castling_rights(chess.BLACK):
            tensor[14, 7, 7] = 1.0

        # Plane 15: En passant
        ep = self.board.ep_square
        if ep is not None:
            r, c = divmod(ep, 8)
            tensor[15, r, c] = 1.0

        # Plane 16: Halfmove clock (normalized to 0-1, capped at 100)
        tensor[16, :, :] = min(self.board.halfmove_clock, 100) / 100.0

        # Plane 17: Fullmove number (log-scaled, normalized)
        tensor[17, :, :] = min(math.log1p(self.board.fullmove_number) / 5.0, 1.0)

        # Planes 18-19: Attacked squares  (OPTIMIZED)
        # Iterate over ~16 occupied pieces instead of 128 is_attacked_by calls.
        # Build the union of attack sets for each colour using board.attacks().
        white_attacks = chess.SquareSet(0)
        for sq in chess.SquareSet(self.board.occupied_co[chess.WHITE]):
            white_attacks |= self.board.attacks(sq)
        for sq in white_attacks:
            r, c = divmod(sq, 8)
            tensor[18, r, c] = 1.0

        black_attacks = chess.SquareSet(0)
        for sq in chess.SquareSet(self.board.occupied_co[chess.BLACK]):
            black_attacks |= self.board.attacks(sq)
        for sq in black_attacks:
            r, c = divmod(sq, 8)
            tensor[19, r, c] = 1.0

        # Planes 20-21: King zones (3×3 around each king)
        for color, plane in [(chess.WHITE, 20), (chess.BLACK, 21)]:
            king_sq = self.board.king(color)
            if king_sq is not None:
                kr, kc = divmod(king_sq, 8)
                for dr in range(-1, 2):
                    for dc in range(-1, 2):
                        nr, nc = kr + dr, kc + dc
                        if 0 <= nr < 8 and 0 <= nc < 8:
                            tensor[plane, nr, nc] = 1.0

        # --- Store in cache (LRU eviction) ---
        _tensor_cache[board_hash] = tensor.copy()
        if len(_tensor_cache) > _TENSOR_CACHE_MAX:
            _tensor_cache.popitem(last=False)  # evict oldest

        return tensor

    def encode_move(self, move):
        """Encode a chess.Move as from_square * 64 + to_square (4096 space)."""
        return move.from_square * 64 + move.to_square

    def decode_move(self, move_idx):
        """Decode a move index back to a chess.Move, handling promotions."""
        from_square = move_idx // 64
        to_square = move_idx % 64
        move = chess.Move(from_square, to_square)
        # Handle pawn promotion
        piece = self.board.piece_at(from_square)
        if piece is not None and piece.piece_type == chess.PAWN:
            if (piece.color == chess.WHITE and chess.square_rank(to_square) == 7) or \
               (piece.color == chess.BLACK and chess.square_rank(to_square) == 0):
                move = chess.Move(from_square, to_square, promotion=chess.QUEEN)
        return move

    def get_valid_moves_mask(self):
        """Return a 4096-dim binary mask of legal moves."""
        mask = np.zeros(4096, dtype=np.float32)
        for move in self.board.legal_moves:
            idx = self.encode_move(move)
            mask[idx] = 1.0
        return mask

    def clone(self):
        """Return a deep copy."""
        return ChessGame(board=self.board.copy())
