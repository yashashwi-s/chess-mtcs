/**
 * Chess Logic wrapper around chess.js
 * chess.js handles all FIDE rules: check, pins, castling, en passant,
 * stalemate, insufficient material, threefold repetition, 50-move rule.
 */

import { Chess, Square, Move } from "chess.js";

export type Color = "w" | "b";

export interface MoveRecord {
  from: string;
  to: string;
  san: string;
  uci: string;
  piece: string;
  captured?: string;
  promotion?: string;
}

export const INITIAL_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
export const FILES = "abcdefgh";

/**
 * Piece image keys for the board renderer.
 * chess.js uses: { type: 'k', color: 'b' } etc.
 * We map to single char: K, Q, R, B, N, P, k, q, r, b, n, p
 */
export function pieceChar(piece: { type: string; color: string }): string {
  return piece.color === "w" ? piece.type.toUpperCase() : piece.type;
}

/**
 * Get all legal moves from a square.
 * Returns array of target square names (e.g. ["e4", "e3"]).
 */
export function getLegalMovesFrom(game: Chess, square: string): Move[] {
  return game.moves({ square: square as Square, verbose: true });
}

/**
 * Convert a chess.js Move to our MoveRecord format.
 */
export function toMoveRecord(move: Move): MoveRecord {
  return {
    from: move.from,
    to: move.to,
    san: move.san,
    uci: move.from + move.to + (move.promotion || ""),
    piece: move.color === "w" ? move.piece.toUpperCase() : move.piece,
    captured: move.captured || undefined,
    promotion: move.promotion || undefined,
  };
}

/**
 * Get the game status string.
 */
export function getGameStatus(game: Chess): string | null {
  if (game.isCheckmate()) {
    return game.turn() === "w" ? "Black wins by checkmate" : "White wins by checkmate";
  }
  if (game.isStalemate()) return "Draw — Stalemate";
  if (game.isThreefoldRepetition()) return "Draw — Threefold repetition";
  if (game.isInsufficientMaterial()) return "Draw — Insufficient material";
  if (game.isDraw()) return "Draw — 50 move rule";
  return null;
}
