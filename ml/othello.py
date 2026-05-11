import numpy as np

class Othello:
    def __init__(self, size=8):
        self.size = size
        self.reset()

    def reset(self):
        self.board = np.zeros((self.size, self.size), dtype=np.int8)
        center = self.size // 2
        self.board[center-1, center-1] = -1
        self.board[center, center] = -1
        self.board[center-1, center] = 1
        self.board[center, center-1] = 1
        self.current_player = 1 # 1 for Black, -1 for White

    def get_valid_moves(self, player=None):
        if player is None:
            player = self.current_player
        valid_moves = []
        for r in range(self.size):
            for c in range(self.size):
                if self.is_valid_move(r, c, player):
                    valid_moves.append((r, c))
        return valid_moves

    def is_valid_move(self, r, c, player):
        if self.board[r, c] != 0:
            return False
        for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]:
            if self.would_flip(r, c, dr, dc, player):
                return True
        return False

    def would_flip(self, r, c, dr, dc, player):
        nr, nc = r + dr, c + dc
        count = 0
        while 0 <= nr < self.size and 0 <= nc < self.size and self.board[nr, nc] == -player:
            nr += dr
            nc += dc
            count += 1
        if count > 0 and 0 <= nr < self.size and 0 <= nc < self.size and self.board[nr, nc] == player:
            return True
        return False

    def apply_move(self, r, c):
        if not self.is_valid_move(r, c, self.current_player):
            raise ValueError(f"Invalid move: ({r}, {c})")
        
        self.board[r, c] = self.current_player
        for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]:
            if self.would_flip(r, c, dr, dc, self.current_player):
                nr, nc = r + dr, c + dc
                while self.board[nr, nc] == -self.current_player:
                    self.board[nr, nc] = self.current_player
                    nr += dr
                    nc += dc
        
        self.current_player = -self.current_player
        # If the next player has no moves, skip their turn
        if len(self.get_valid_moves()) == 0:
            self.current_player = -self.current_player
            # If both have no moves, the game is over (handled by is_terminal)

    def is_terminal(self):
        return len(self.get_valid_moves(1)) == 0 and len(self.get_valid_moves(-1)) == 0

    def get_winner(self):
        score = np.sum(self.board)
        if score > 0: return 1
        if score < 0: return -1
        return 0

    def get_state_tensor(self):
        # Channel 0: Current player's pieces
        # Channel 1: Opponent's pieces
        player_board = (self.board == self.current_player).astype(np.float32)
        opponent_board = (self.board == -self.current_player).astype(np.float32)
        return np.stack([player_board, opponent_board], axis=0)

    def __str__(self):
        return str(self.board)
