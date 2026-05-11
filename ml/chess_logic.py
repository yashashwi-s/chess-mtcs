import chess
import numpy as np

class ChessGame:
    def __init__(self, board=None):
        self.board = board if board else chess.Board()

    def get_state_tensor(self):
        """
        Encode the board as an 18x8x8 float tensor.
        Planes 0-5:  White P, N, B, R, Q, K
        Planes 6-11: Black p, n, b, r, q, k
        Plane 12:    Active player (1.0 if White to move)
        Plane 13:    White castling rights
        Plane 14:    Black castling rights
        Planes 15-17: reserved / padding
        """
        tensor = np.zeros((18, 8, 8), dtype=np.float32)

        for square, piece in self.board.piece_map().items():
            r, c = divmod(square, 8)
            plane = piece.piece_type - 1  # 0..5
            if piece.color == chess.BLACK:
                plane += 6
            tensor[plane, r, c] = 1.0

        # Turn
        if self.board.turn == chess.WHITE:
            tensor[12, :, :] = 1.0

        # Castling
        if self.board.has_queenside_castling_rights(chess.WHITE): tensor[13, 0, 0] = 1.0
        if self.board.has_kingside_castling_rights(chess.WHITE):  tensor[13, 0, 7] = 1.0
        if self.board.has_queenside_castling_rights(chess.BLACK): tensor[14, 7, 0] = 1.0
        if self.board.has_kingside_castling_rights(chess.BLACK):  tensor[14, 7, 7] = 1.0

        return tensor

    def encode_move(self, move):
        """Simplified move encoding: from_square * 64 + to_square (4096 space)."""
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
