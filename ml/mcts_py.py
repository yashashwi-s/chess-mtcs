"""
Pure-Python MCTS for Elo estimation games.
Used only for evaluation — the fast Go engine handles training self-play.
"""
import math
import numpy as np
import chess
import torch
from ml.chess_logic import ChessGame


class MCTSNode:
    __slots__ = ['parent', 'children', 'visit_count', 'value_sum', 'prior', 'game', 'move_idx']

    def __init__(self, game: ChessGame, move_idx: int = -1, parent=None, prior: float = 0.0):
        self.parent = parent
        self.children: dict[int, 'MCTSNode'] = {}
        self.visit_count = 0
        self.value_sum = 0.0
        self.prior = prior
        self.game = game
        self.move_idx = move_idx

    @property
    def is_leaf(self):
        return len(self.children) == 0

    @property
    def q_value(self):
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count


class PythonMCTS:
    """Monte-Carlo Tree Search using a neural net for leaf evaluation."""

    def __init__(self, model, device, c_puct=1.41):
        self.model = model
        self.device = device
        self.c_puct = c_puct

    @torch.no_grad()
    def _evaluate(self, game: ChessGame):
        """Run neural net on a position, return (policy[4096], value)."""
        state = game.get_state_tensor()
        state_t = torch.from_numpy(state).unsqueeze(0).to(self.device)
        policy_logits, value = self.model(state_t)
        policy = torch.softmax(policy_logits, dim=1).cpu().numpy().flatten()
        value = value.cpu().item()
        return policy, value

    def _select_child(self, node: MCTSNode) -> MCTSNode:
        best_child = None
        best_ucb = -math.inf
        for child in node.children.values():
            q = child.q_value
            u = self.c_puct * child.prior * math.sqrt(node.visit_count) / (1.0 + child.visit_count)
            ucb = q + u
            if ucb > best_ucb:
                best_ucb = ucb
                best_child = child
        return best_child

    def _expand(self, node: MCTSNode) -> float:
        board = node.game.board
        if board.is_game_over():
            result = board.result()
            if result == '1-0':
                return 1.0 if board.turn == chess.BLACK else -1.0
            elif result == '0-1':
                return 1.0 if board.turn == chess.WHITE else -1.0
            return 0.0

        policy, value = self._evaluate(node.game)

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return 0.0

        # Normalize policy over legal moves
        policy_sum = 0.0
        for mv in legal_moves:
            idx = node.game.encode_move(mv)
            policy_sum += policy[idx]
        if policy_sum == 0:
            policy_sum = 1.0

        for mv in legal_moves:
            idx = node.game.encode_move(mv)
            prior = policy[idx] / policy_sum
            child_game = node.game.clone()
            child_game.board.push(mv)
            node.children[idx] = MCTSNode(child_game, idx, node, prior)

        return value

    def _backpropagate(self, node: MCTSNode, value: float):
        while node is not None:
            node.visit_count += 1
            node.value_sum += value
            value = -value
            node = node.parent

    def search(self, game: ChessGame, num_simulations: int = 100, temperature: float = 1.0):
        """
        Run MCTS and return (best_move, policy_4096).
        """
        root = MCTSNode(game)
        self._expand(root)

        for _ in range(num_simulations):
            node = root
            while not node.is_leaf:
                node = self._select_child(node)
            value = self._expand(node)
            self._backpropagate(node, value)

        # Build policy from visit counts
        policy = np.zeros(4096, dtype=np.float32)
        for move_idx, child in root.children.items():
            policy[move_idx] = child.visit_count

        total = policy.sum()
        if total > 0:
            if temperature < 0.01:
                # Greedy
                best = np.argmax(policy)
                policy = np.zeros(4096, dtype=np.float32)
                policy[best] = 1.0
            else:
                policy = policy ** (1.0 / temperature)
                policy /= policy.sum()

        # Sample move
        if policy.sum() > 0:
            chosen_idx = np.random.choice(4096, p=policy)
        else:
            # Fallback: random legal move
            legal = list(game.board.legal_moves)
            if not legal:
                return None, policy
            chosen_idx = game.encode_move(np.random.choice(legal))

        # Decode move
        chosen_move = game.decode_move(chosen_idx)
        # Verify it's legal
        if chosen_move not in game.board.legal_moves:
            # Fallback: pick the most-visited legal move
            best_visits = -1
            for mv in game.board.legal_moves:
                idx = game.encode_move(mv)
                if root.children.get(idx) and root.children[idx].visit_count > best_visits:
                    best_visits = root.children[idx].visit_count
                    chosen_move = mv

        return chosen_move, policy
