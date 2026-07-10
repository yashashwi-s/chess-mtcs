const API_BASE = "/api";

export interface EngineResponse {
  move: string | null;
  score_cp: number;
  depth: number;
  nodes: number;
  time_ms: number;
  stockfish_move?: string | null;
  stockfish_score_cp?: number;
  error?: string;
}

export interface WatchMoveResponse {
  move: string | null;
  player: "engine" | "stockfish";
  score_cp?: number;
  error?: string;
}

export async function getEngineMove(
  fen: string,
  timeLimit: number
): Promise<EngineResponse> {
  // Timeout = think time + 15s buffer for network/overhead
  const timeout = (timeLimit + 15) * 1000;
  const res = await fetch(`${API_BASE}/move`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ fen, time_limit: timeLimit }),
    signal: AbortSignal.timeout(timeout),
  });
  if (!res.ok) throw new Error(`Engine error: ${res.status}`);
  return res.json();
}


export async function getWatchMove(
  fen: string,
  player: "engine" | "stockfish",
  signal?: AbortSignal
): Promise<WatchMoveResponse> {
  const res = await fetch(`${API_BASE}/watch_move`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ fen, player }),
    signal,
  });
  if (!res.ok) throw new Error(`Watch move error: ${res.status}`);
  return res.json();
}

export async function checkStatus(): Promise<boolean> {
  try {
    const res = await fetch(`${API_BASE}/status`);
    return res.ok;
  } catch {
    return false;
  }
}
