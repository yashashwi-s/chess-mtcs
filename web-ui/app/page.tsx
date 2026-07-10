"use client";

import { useState, useCallback, useEffect, useRef, Fragment } from "react";
import { Chess, Square, Move } from "chess.js";
import { FILES, MoveRecord, pieceChar, getLegalMovesFrom, toMoveRecord, getGameStatus } from "@/lib/chess";
import { PIECE_IMAGES } from "@/lib/pieces";
import { getEngineMove, getWatchMove, checkStatus } from "@/lib/api";

const INITIAL_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
type Color = "w" | "b";
type Screen = "lobby" | "game";
type GameMode = "play" | "self-play" | "vs-stockfish";

interface EngineInfo {
  depth: number; nodes: number; timeMs: number;
  eval: number; sfMove?: string; sfEval?: number;
}

/* ═══ Root ═══ */
export default function Home() {
  const [screen, setScreen] = useState<Screen>("lobby");
  const [playerColor, setPlayerColor] = useState<Color | "random">("random");
  const [resolvedColor, setResolvedColor] = useState<Color>("w");
  const [timeLimit, setTimeLimit] = useState(10);
  const [gameMode, setGameMode] = useState<GameMode>("play");
  const [connected, setConnected] = useState(false);
  const [gameKey, setGameKey] = useState(0);

  useEffect(() => { checkStatus().then(setConnected); }, []);

  const startGame = (mode: GameMode) => {
    setGameMode(mode);
    const color: Color = mode !== "play" ? "w"
      : playerColor === "random" ? (Math.random() < 0.5 ? "w" : "b")
      : playerColor;
    setResolvedColor(color);
    setGameKey((k) => k + 1);
    setScreen("game");
  };

  if (screen === "lobby") {
    return (
      <LobbyScreen
        playerColor={playerColor} setPlayerColor={setPlayerColor}
        timeLimit={timeLimit} setTimeLimit={setTimeLimit}
        connected={connected} onStart={startGame}
      />
    );
  }

  return (
    <GameScreen
      key={gameKey}
      playerColor={resolvedColor}
      timeLimit={timeLimit}
      gameMode={gameMode}
      onBack={() => setScreen("lobby")}
    />
  );
}

/* ═══════════════════════════════════════════════════════════
   LOBBY SCREEN
   ═══════════════════════════════════════════════════════════ */
function LobbyScreen({
  playerColor, setPlayerColor, timeLimit, setTimeLimit, connected, onStart,
}: {
  playerColor: Color | "random";
  setPlayerColor: (c: Color | "random") => void;
  timeLimit: number;
  setTimeLimit: (t: number) => void;
  connected: boolean;
  onStart: (mode: GameMode) => void;
}) {
  return (
    <div className="min-h-screen flex items-center justify-center bg-surface-primary p-4">
      <div className="w-full max-w-md">
        {/* Logo */}
        <div className="text-center mb-10">
          <div className="text-6xl mb-3">♞</div>
          <h1 className="text-3xl font-bold tracking-tight text-white">Nexus Chess</h1>
          <p className="text-gray-500 text-sm mt-2">Neural Network Engine • Alpha-Beta Search</p>
        </div>

        {/* Card */}
        <div className="bg-surface-card border border-white/5 rounded-xl p-6 space-y-6">
          {/* Connection */}
          <div className="flex items-center gap-2 text-sm">
            <div className={`w-2 h-2 rounded-full ${connected
              ? "bg-emerald-400 shadow-[0_0_6px_theme(colors.emerald.400)]"
              : "bg-red-400 shadow-[0_0_6px_theme(colors.red.400)]"}`} />
            <span className="text-gray-400">
              {connected ? "Engine connected" : "Engine offline — start server first"}
            </span>
          </div>

          {/* Play As */}
          <div>
            <label className="text-xs font-semibold uppercase tracking-wider text-gray-500 mb-3 block">
              Play as
            </label>
            <div className="grid grid-cols-3 gap-2">
              {(["w", "random", "b"] as const).map((c) => (
                <button key={c} onClick={() => setPlayerColor(c)}
                  className={`py-3 rounded-lg text-sm font-semibold transition-all ${
                    playerColor === c
                      ? "bg-accent text-white shadow-lg shadow-accent/25"
                      : "bg-surface-secondary text-gray-400 hover:bg-surface-card-hover hover:text-white"
                  }`}>
                  {c === "w" ? "♔ White" : c === "b" ? "♚ Black" : "🎲 Random"}
                </button>
              ))}
            </div>
          </div>

          {/* Engine Time */}
          <div>
            <label className="text-xs font-semibold uppercase tracking-wider text-gray-500 mb-3 block">
              Engine think time
            </label>
            <div className="grid grid-cols-4 gap-2">
              {[5, 10, 20, 30].map((t) => (
                <button key={t} onClick={() => setTimeLimit(t)}
                  className={`py-2.5 rounded-lg text-sm font-medium transition-all ${
                    timeLimit === t
                      ? "bg-accent text-white shadow-lg shadow-accent/25"
                      : "bg-surface-secondary text-gray-400 hover:bg-surface-card-hover hover:text-white"
                  }`}>
                  {t}s
                </button>
              ))}
            </div>
          </div>

          {/* Game Mode Buttons */}
          <div className="space-y-2">
            <button suppressHydrationWarning onClick={() => onStart("play")} disabled={!connected}
              className="w-full py-4 rounded-xl bg-accent text-white font-bold text-lg
                         hover:bg-accent-hover hover:-translate-y-0.5
                         shadow-lg shadow-accent/30 hover:shadow-xl hover:shadow-accent/40
                         transition-all disabled:opacity-40 disabled:cursor-not-allowed disabled:hover:translate-y-0">
              ⚔ Play vs Engine
            </button>
            <div className="grid grid-cols-2 gap-2">
              <button suppressHydrationWarning onClick={() => onStart("self-play")} disabled={!connected}
                className="py-3 rounded-xl bg-surface-secondary text-gray-300 font-semibold text-sm
                           hover:bg-surface-card-hover hover:-translate-y-0.5 transition-all
                           disabled:opacity-40 disabled:cursor-not-allowed disabled:hover:translate-y-0">
                🔄 Engine vs Itself
              </button>
              <button suppressHydrationWarning onClick={() => onStart("vs-stockfish")} disabled={!connected}
                className="py-3 rounded-xl bg-surface-secondary text-gray-300 font-semibold text-sm
                           hover:bg-surface-card-hover hover:-translate-y-0.5 transition-all
                           disabled:opacity-40 disabled:cursor-not-allowed disabled:hover:translate-y-0">
                🐟 Engine vs Stockfish
              </button>
            </div>
          </div>
        </div>

        <p className="text-center text-gray-600 text-xs mt-6">
          Start server: <code className="text-gray-500">mamba run -n chess python web/server.py</code>
        </p>
      </div>
    </div>
  );
}

/* ═══════════════════════════════════════════════════════════
   GAME SCREEN
   ═══════════════════════════════════════════════════════════ */
function GameScreen({
  playerColor, timeLimit, gameMode, onBack,
}: {
  playerColor: Color; timeLimit: number; gameMode: GameMode; onBack: () => void;
}) {
  const gameRef = useRef(new Chess());
  const [, forceUpdate] = useState(0);
  const rerender = () => forceUpdate((n) => n + 1);
  const [moves, setMoves] = useState<MoveRecord[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [legalTargets, setLegalTargets] = useState<string[]>([]);
  const [lastMove, setLastMove] = useState<{ from: string; to: string } | null>(null);
  const [thinking, setThinking] = useState(false);
  const [engineInfo, setEngineInfo] = useState<EngineInfo | null>(null);
  const [gameOver, setGameOver] = useState<string | null>(null);
  const [pendingPromo, setPendingPromo] = useState<{ from: string; to: string; isPremove?: boolean } | null>(null);
  const [premove, _setPremove] = useState<{ from: string; to: string; promotion?: string } | null>(null);
  const premoveRef = useRef<{ from: string; to: string; promotion?: string } | null>(null);
  const setPremove = (p: { from: string; to: string; promotion?: string } | null) => {
    premoveRef.current = p;
    _setPremove(p);
  };
  const [watchPaused, setWatchPaused] = useState(false);
  const watchRef = useRef(false);
  const loopIdRef = useRef(0);
  const abortControllerRef = useRef<AbortController | null>(null);
  const flipped = gameMode === "play" ? playerColor === "b" : false;

  const game = gameRef.current;
  const isWatch = gameMode === "self-play" || gameMode === "vs-stockfish";

  // Start the game
  useEffect(() => {
    const loopId = ++loopIdRef.current;
    abortControllerRef.current = new AbortController();
    if (gameMode === "play" && playerColor === "b") {
      requestEngineMove(loopId);
    } else if (isWatch) {
      runWatchLoop(loopId);
    }
    return () => { 
      loopIdRef.current++; 
      abortControllerRef.current?.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  /* ── Watch Mode Loop ── */
  const runWatchLoop = useCallback(async (myLoopId: number) => {
    const currentLoopGame = gameRef.current;
    while (loopIdRef.current === myLoopId && gameRef.current === currentLoopGame) {
      const g = currentLoopGame;
      if (g.isGameOver()) {
        setGameOver(getGameStatus(g) || "Game Over");
        return;
      }
      setThinking(true);

      try {
        let player: "engine" | "stockfish";
        if (gameMode === "self-play") {
          player = "engine";
        } else {
          // vs-stockfish: engine plays White, Stockfish plays Black
          player = g.turn() === "w" ? "engine" : "stockfish";
        }

        const resp = await getWatchMove(g.fen(), player, abortControllerRef.current?.signal);
        if (loopIdRef.current !== myLoopId || gameRef.current !== currentLoopGame) return;
        if (resp.move && !g.isGameOver()) {
          const from = resp.move.substring(0, 2) as Square;
          const to = resp.move.substring(2, 4) as Square;
          const promotion = resp.move.length > 4 ? resp.move[4] : undefined;
          try {
            const m = g.move({ from, to, promotion });
            if (m) {
              setMoves((prev) => [...prev, toMoveRecord(m)]);
              setLastMove({ from: m.from, to: m.to });
            }
          } catch (e) {
            console.warn("Illegal watch move:", resp.move, e);
          }
          if (resp.score_cp !== undefined) {
            setEngineInfo((prev) => ({
              depth: prev?.depth ?? 0, nodes: prev?.nodes ?? 0,
              timeMs: prev?.timeMs ?? 0, eval: resp.score_cp!,
            }));
          }
          rerender();
          const status = getGameStatus(g);
          if (status) { setGameOver(status); setThinking(false); return; }
        }
      } catch (err) {
        console.error("Watch error:", err);
      }

      setThinking(false);
      // Small delay between moves for watchability
      await new Promise((r) => setTimeout(r, 500));
    }
  }, [gameMode]);

  /* ── Player vs Engine Move ── */
  const requestEngineMove = useCallback(async (myLoopId?: number) => {
    setThinking(true);
    const currentLoopGame = gameRef.current;
    const currentLoopId = myLoopId ?? loopIdRef.current;
    try {
      const g = currentLoopGame;
      const resp = await getEngineMove(g.fen(), timeLimit); // We could add signal here too if needed
      if (gameRef.current !== currentLoopGame || loopIdRef.current !== currentLoopId) return;
      if (resp.move && !g.isGameOver()) {
        const from = resp.move.substring(0, 2) as Square;
        const to = resp.move.substring(2, 4) as Square;
        const promotion = resp.move.length > 4 ? resp.move[4] : undefined;
        try {
          const m = g.move({ from, to, promotion });
          if (m) {
            setMoves((prev) => [...prev, toMoveRecord(m)]);
            setLastMove({ from: m.from, to: m.to });
          }
        } catch {
          console.warn("Engine returned illegal move:", resp.move);
        }
        setEngineInfo({
          depth: resp.depth, nodes: resp.nodes, timeMs: resp.time_ms,
          eval: resp.score_cp, sfMove: resp.stockfish_move ?? undefined,
          sfEval: resp.stockfish_score_cp,
        });
        rerender();
        const status = getGameStatus(g);
        if (status) {
          setGameOver(status);
        } else if (premoveRef.current) {
          const pm = premoveRef.current;
          setPremove(null);
          try {
            const pmMove = g.move({ from: pm.from as Square, to: pm.to as Square, promotion: pm.promotion });
            if (pmMove) {
              setMoves((prev) => [...prev, toMoveRecord(pmMove)]);
              setLastMove({ from: pmMove.from, to: pmMove.to });
              rerender();
              const pmStatus = getGameStatus(g);
              if (pmStatus) setGameOver(pmStatus);
              else setTimeout(() => requestEngineMove(currentLoopId), 50);
            }
          } catch {
            console.log("Premove was illegal, ignoring");
          }
        }
      }
    } catch (err) {
      console.error("Engine error:", err);
    }
    setThinking(false);
  }, [timeLimit]);

  /* ── Human interaction ── */
  const queuePremove = (from: string, to: string, promotion?: string) => {
    const g = gameRef.current;
    const piece = g.get(from as Square);
    if (piece && piece.type === "p" && (to[1] === "8" || to[1] === "1") && !promotion) {
      setPendingPromo({ from, to, isPremove: true });
      return;
    }
    setPremove({ from, to, promotion });
    setSelected(null);
    setLegalTargets([]);
  };

  const handleSquareClick = (sq: string) => {
    if (gameOver || isWatch) return;
    const g = gameRef.current;
    const isOurTurn = g.turn() === playerColor && !thinking;

    if (selected) {
      if (isOurTurn && legalTargets.includes(sq)) {
        attemptMove(selected, sq);
        return;
      } else if (thinking && sq !== selected) {
        queuePremove(selected, sq);
        return;
      }
    }

    const piece = g.get(sq as Square);
    if (piece && piece.color === playerColor) {
      setSelected(sq);
      if (isOurTurn) {
        const lm = getLegalMovesFrom(g, sq);
        setLegalTargets(lm.map((m) => m.to));
      } else if (thinking) {
        setLegalTargets([]);
      }
    } else {
      setSelected(null);
      setLegalTargets([]);
      setPremove(null);
    }
  };

  const attemptMove = (from: string, to: string, promotion?: string) => {
    const g = gameRef.current;
    const piece = g.get(from as Square);
    if (piece && piece.type === "p" && (to[1] === "8" || to[1] === "1") && !promotion) {
      setPendingPromo({ from, to });
      return;
    }
    try {
      const m = g.move({ from: from as Square, to: to as Square, promotion });
      if (m) {
        setMoves((prev) => [...prev, toMoveRecord(m)]);
        setLastMove({ from: m.from, to: m.to });
        setSelected(null); setLegalTargets([]);
        rerender();
        const status = getGameStatus(g);
        if (status) { setGameOver(status); }
        else { requestEngineMove(); }
      }
    } catch {
      setSelected(null); setLegalTargets([]);
    }
  };

  const handlePromo = (piece: string) => {
    if (!pendingPromo) return;
    const { from, to, isPremove } = pendingPromo;
    setPendingPromo(null);
    if (isPremove) {
      queuePremove(from, to, piece);
    } else {
      attemptMove(from, to, piece);
    }
  };

  const handleDragStart = (e: React.MouseEvent, sq: string) => {
    if (isWatch) return;
    const g = gameRef.current;
    const piece = g.get(sq as Square);
    if (!piece || gameOver) return;
    if (piece.color !== playerColor) return;

    const isOurTurn = g.turn() === playerColor && !thinking;
    let targets: string[] = [];

    if (isOurTurn) {
      setSelected(sq);
      const lm = getLegalMovesFrom(g, sq);
      targets = lm.map((m) => m.to);
      setLegalTargets(targets);
    } else if (thinking) {
      setSelected(sq);
      setLegalTargets([]);
    } else {
      return;
    }

    let isDrag = false;
    const startX = e.clientX;
    const startY = e.clientY;

    const pChar = pieceChar(piece);
    const ghost = document.createElement("img");
    ghost.src = PIECE_IMAGES[pChar];
    ghost.style.cssText = "position:fixed;pointer-events:none;z-index:9999;width:70px;height:70px;filter:drop-shadow(2px 4px 6px rgba(0,0,0,0.4));";

    const onMouseMove = (ev: MouseEvent) => {
      if (!isDrag && (Math.abs(ev.clientX - startX) > 3 || Math.abs(ev.clientY - startY) > 3)) {
        isDrag = true;
        document.body.appendChild(ghost);
      }
      if (isDrag) {
        ghost.style.left = `${ev.clientX - 35}px`;
        ghost.style.top = `${ev.clientY - 35}px`;
      }
    };
    const onMouseUp = (ev: MouseEvent) => {
      document.removeEventListener("mousemove", onMouseMove);
      document.removeEventListener("mouseup", onMouseUp);
      
      if (isDrag) {
        ghost.remove();
        const el = document.elementFromPoint(ev.clientX, ev.clientY);
        const sqEl = el?.closest<HTMLElement>("[data-sq]");
        const toSq = sqEl?.dataset.sq;
        if (toSq && toSq !== sq) {
          if (isOurTurn && targets.includes(toSq as Square)) {
            attemptMove(sq, toSq);
          } else if (thinking) {
            queuePremove(sq, toSq);
          }
        }
        if (!pendingPromo) { setSelected(null); setLegalTargets([]); }
      }
    };
    document.addEventListener("mousemove", onMouseMove);
    document.addEventListener("mouseup", onMouseUp);
  };

  const newGame = () => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = new AbortController();
    const loopId = ++loopIdRef.current;
    gameRef.current = new Chess();
    setMoves([]); setSelected(null); setLegalTargets([]);
    setLastMove(null); setThinking(false); setEngineInfo(null);
    setGameOver(null); setPendingPromo(null); setWatchPaused(false);
    rerender();
    if (gameMode === "play" && playerColor === "b") {
      setTimeout(() => requestEngineMove(loopId), 100);
    } else if (isWatch) {
      setTimeout(() => runWatchLoop(loopId), 100);
    }
  };

  const board = game.board();
  const turnLabel = game.turn() === "w" ? "White" : "Black";

  /* ── Game Over Result ── */
  const gameResult = (() => {
    if (!gameOver) return null;
    const g = gameRef.current;
    if (g.isCheckmate()) {
      const winner = g.turn() === "w" ? "Black" : "White";
      const loser = g.turn() === "w" ? "White" : "Black";
      let resultLine = `${winner} wins by checkmate!`;
      if (gameMode === "play") {
        const playerWon = (winner === "White" && playerColor === "w") || (winner === "Black" && playerColor === "b");
        resultLine = playerWon ? "🎉 You win by checkmate!" : "💀 You lost by checkmate";
      } else if (gameMode === "vs-stockfish") {
        const engineWon = winner === "White"; // Engine always white
        resultLine = engineWon ? "🤖 Engine wins by checkmate!" : "🐟 Stockfish wins by checkmate!";
      }
      return { title: "Checkmate", subtitle: resultLine, score: winner === "White" ? "1-0" : "0-1" };
    }
    if (g.isStalemate()) return { title: "Stalemate", subtitle: `${turnLabel} has no legal moves`, score: "½-½" };
    if (g.isThreefoldRepetition()) return { title: "Draw", subtitle: "Threefold repetition", score: "½-½" };
    if (g.isInsufficientMaterial()) return { title: "Draw", subtitle: "Insufficient material", score: "½-½" };
    if (g.isDraw()) return { title: "Draw", subtitle: "50-move rule", score: "½-½" };
    return { title: "Game Over", subtitle: gameOver, score: "" };
  })();

  /* ── Mode Label ── */
  const modeLabel = gameMode === "play" ? "You vs Engine"
    : gameMode === "self-play" ? "Engine vs Engine"
    : "Engine (White) vs Stockfish (Black)";

  return (
    <div className="h-screen flex flex-col bg-surface-primary">
      {/* Header */}
      <header className="flex items-center justify-between px-6 py-3 bg-surface-secondary border-b border-white/5">
        <button onClick={() => { loopIdRef.current = 0; onBack(); }}
          className="text-gray-400 hover:text-white transition text-sm">← Menu</button>
        <div className="flex items-center gap-2.5">
          <span className="text-accent text-2xl">♞</span>
          <span className="text-lg font-bold text-white tracking-tight">Nexus Chess</span>
          <span className="text-xs text-gray-500 border border-white/10 rounded px-2 py-0.5">{modeLabel}</span>
        </div>
        <div className="flex items-center gap-3">
          {game.inCheck() && !game.isGameOver() && (
            <span className="text-red-400 text-sm font-semibold animate-pulse">Check!</span>
          )}
          <button onClick={newGame}
            className="px-4 py-2 bg-accent text-white text-sm font-semibold rounded-lg hover:bg-accent-hover transition">
            New Game
          </button>
        </div>
      </header>

      {/* Game Area */}
      <main className="flex-1 flex items-center justify-center gap-5 p-4 overflow-hidden">
        {/* Eval Bar */}
        <EvalBar cp={engineInfo?.eval ?? 0} flipped={flipped} />

        {/* Board */}
        <div className="flex flex-col items-center gap-1">
          {/* Top player */}
          <PlayerLabel
            name={gameMode === "play" ? "Nexus Engine"
              : gameMode === "self-play" ? "Nexus (Black)"
              : "Stockfish (Black)"}
            isThinking={thinking && (game.turn() === (flipped ? "w" : "b"))}
            depth={engineInfo?.depth}
          />

          <div className="flex gap-1">
            {/* Rank numbers */}
            <div className="flex flex-col justify-around py-0.5">
              {Array.from({ length: 8 }, (_, i) => (
                <span key={i} className="text-[10px] font-mono text-gray-600 w-4 text-center">
                  {flipped ? i + 1 : 8 - i}
                </span>
              ))}
            </div>

            {/* Board */}
            <div className="grid grid-cols-8 grid-rows-8 rounded-lg overflow-hidden shadow-2xl ring-1 ring-black/30"
              style={{ width: "min(560px, 70vh)", height: "min(560px, 70vh)" }}>
              {Array.from({ length: 64 }, (_, i) => {
                const dR = i >> 3, dC = i & 7;
                const bR = flipped ? 7 - dR : dR;
                const bC = flipped ? 7 - dC : dC;
                const sq = FILES[bC] + (8 - bR);
                const piece = board[bR][bC];
                const light = (dR + dC) % 2 === 0;
                const isHL = lastMove && (sq === lastMove.from || sq === lastMove.to);
                const isSel = sq === selected;
                const isLegal = legalTargets.includes(sq);
                const isCapture = isLegal && !!piece;
                const isPremove = premove && (sq === premove.from || sq === premove.to);
                const isCheck = game.inCheck() && piece?.type === "k" && piece.color === game.turn();

                let bg = light ? "bg-board-light" : "bg-board-dark";
                if (isHL) bg = light ? "bg-board-light-hl" : "bg-board-dark-hl";
                if (isSel) bg = light ? "bg-board-light-sel" : "bg-board-dark-sel";

                let overlay = "";
                if (isCheck) overlay = "bg-red-500/80 shadow-[inset_0_0_20px_rgba(255,0,0,0.8)]";
                else if (isPremove) overlay = "bg-red-500/50";

                return (
                  <div key={i} data-sq={sq}
                    className={`relative flex items-center justify-center cursor-pointer select-none ${bg}`}
                    onMouseDown={(e) => { 
                      if (e.button === 2) { setPremove(null); return; } // Right click cancels premove
                      handleSquareClick(sq); 
                      if (piece) handleDragStart(e, sq); 
                    }}
                    onContextMenu={(e) => e.preventDefault()}>
                    {overlay && <div className={`absolute inset-0 pointer-events-none ${overlay}`} />}
                    {piece && (
                      /* eslint-disable-next-line @next/next/no-img-element */
                      <img src={PIECE_IMAGES[pieceChar(piece)]} alt={piece.type}
                        className="w-[85%] h-[85%] pointer-events-none drop-shadow-[1px_2px_2px_rgba(0,0,0,0.3)]"
                        draggable={false} />
                    )}
                    {isLegal && !isCapture && <div className="absolute w-[28%] h-[28%] rounded-full bg-black/[0.12]" />}
                    {isCapture && <div className="absolute inset-[4px] rounded-full border-[5px] border-black/[0.12]" />}
                  </div>
                );
              })}
            </div>
          </div>

          {/* File labels */}
          <div className="flex justify-around ml-5" style={{ width: "min(560px, 70vh)" }}>
            {Array.from({ length: 8 }, (_, c) => (
              <span key={c} className="text-[10px] font-mono text-gray-600 text-center">
                {flipped ? FILES[7 - c] : FILES[c]}
              </span>
            ))}
          </div>

          {/* Bottom player */}
          <PlayerLabel
            name={gameMode === "play" ? `You (${playerColor === "w" ? "White" : "Black"})`
              : gameMode === "self-play" ? "Nexus (White)"
              : "Nexus Engine (White)"}
            isThinking={thinking && (game.turn() === (flipped ? "b" : "w"))}
          />
        </div>

        {/* Side Panel */}
        <div className="flex flex-col gap-3 w-64 max-h-[70vh] overflow-y-auto">
          {/* Moves */}
          <SideCard title="Moves"><MoveListPanel moves={moves} /></SideCard>

          {/* Engine Info */}
          {engineInfo && (
            <SideCard title="Engine Info">
              <div className="grid grid-cols-2 gap-3">
                <InfoItem label="Depth" value={`${engineInfo.depth}`} />
                <InfoItem label="Nodes" value={fmtNum(engineInfo.nodes)} />
                <InfoItem label="Time" value={`${(engineInfo.timeMs / 1000).toFixed(1)}s`} />
                <InfoItem label="Eval" value={fmtEval(engineInfo.eval)} mono />
              </div>
            </SideCard>
          )}

          {/* SF Comparison (play mode only) */}
          {gameMode === "play" && engineInfo?.sfMove && (
            <SideCard title="vs Stockfish">
              <div className="grid grid-cols-2 gap-3">
                <InfoItem label="SF Move" value={engineInfo.sfMove} mono />
                <InfoItem label="SF Eval" value={fmtEval(engineInfo.sfEval ?? 0)} mono />
                <div className="col-span-2">
                  {(() => {
                    const last = moves.length > 0 ? moves[moves.length - 1].uci : "";
                    const agrees = last === engineInfo.sfMove;
                    return <InfoItem label="Agrees?" value={agrees ? "✓ Yes" : "✗ No"}
                      color={agrees ? "text-emerald-400" : "text-red-400"} />;
                  })()}
                </div>
              </div>
            </SideCard>
          )}

          {/* Game Status */}
          <div className={`px-4 py-3 rounded-xl text-sm font-medium text-center border ${
            game.inCheck() && !game.isGameOver()
              ? "bg-red-500/10 border-red-500/20 text-red-400"
              : "bg-surface-secondary border-white/5 text-gray-400"
          }`}>
            {game.isGameOver() ? gameResult?.title
              : thinking ? `${turnLabel} thinking…`
              : isWatch ? "Watching…"
              : game.inCheck() ? `${turnLabel} is in check!`
              : `${turnLabel} to move`}
          </div>
        </div>
      </main>

      {/* Promotion Dialog */}
      {pendingPromo && (
        <Overlay>
          <div className="bg-surface-card border border-white/10 rounded-xl p-6 text-center">
            <h3 className="text-base font-bold mb-4 text-white">Promote to</h3>
            <div className="flex gap-3">
              {["q", "r", "b", "n"].map((pc) => {
                const imgKey = playerColor === "w" ? pc.toUpperCase() : pc;
                return (
                  <button key={pc} onClick={() => handlePromo(pc)}
                    className="w-16 h-16 bg-surface-secondary border-2 border-white/10 rounded-lg flex items-center justify-center hover:border-accent hover:scale-110 transition-all">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img src={PIECE_IMAGES[imgKey]} alt={pc} className="w-12 h-12" />
                  </button>
                );
              })}
            </div>
          </div>
        </Overlay>
      )}

      {/* Game Over */}
      {gameOver && gameResult && (
        <Overlay>
          <div className="bg-surface-card border border-white/10 rounded-xl p-8 text-center max-w-sm">
            <div className="text-5xl mb-3">
              {gameResult.title === "Checkmate" ? (gameResult.subtitle.includes("You win") ? "🏆" : gameResult.subtitle.includes("You lost") ? "😔" : "⚔") : "🤝"}
            </div>
            <h3 className="text-2xl font-bold text-white mb-1">{gameResult.title}</h3>
            {gameResult.score && (
              <span className="inline-block px-3 py-1 bg-accent/20 text-accent rounded-full text-sm font-mono font-bold mb-2">
                {gameResult.score}
              </span>
            )}
            <p className="text-gray-400 text-sm mb-2">{gameResult.subtitle}</p>
            <p className="text-gray-600 text-xs mb-6">{moves.length} moves played</p>
            <div className="flex gap-3 justify-center">
              <button onClick={newGame}
                className="px-6 py-3 bg-accent text-white font-semibold rounded-lg hover:bg-accent-hover transition">
                Play Again
              </button>
              <button onClick={() => { loopIdRef.current = 0; onBack(); }}
                className="px-6 py-3 bg-surface-secondary text-gray-300 font-semibold rounded-lg hover:bg-surface-card-hover transition">
                Menu
              </button>
            </div>
          </div>
        </Overlay>
      )}
    </div>
  );
}

/* ═══ Sub-Components ═══ */

function Overlay({ children }: { children: React.ReactNode }) {
  return (
    <div className="fixed inset-0 bg-black/60 backdrop-blur-sm flex items-center justify-center z-50">
      {children}
    </div>
  );
}

function PlayerLabel({ name, isThinking, depth }: { name: string; isThinking: boolean; depth?: number }) {
  return (
    <div className="flex items-center gap-2 py-1 text-sm text-gray-400">
      <div className={`w-2 h-2 rounded-full bg-accent ${isThinking ? "animate-pulse_dot" : "opacity-30"}`} />
      <span className="font-medium">{name}</span>
      {depth !== undefined && <span className="text-gray-600 font-mono text-xs">d{depth}</span>}
    </div>
  );
}

function SideCard({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="bg-surface-card border border-white/5 rounded-xl p-4">
      <h3 className="text-[11px] font-semibold uppercase tracking-wider text-gray-500 mb-3">{title}</h3>
      {children}
    </div>
  );
}

function EvalBar({ cp, flipped }: { cp: number; flipped: boolean }) {
  const clamped = Math.max(-1000, Math.min(1000, cp));
  const whitePct = Math.max(3, Math.min(97, 50 + (clamped / 1000) * 45));
  return (
    <div className="flex flex-col items-center gap-1.5">
      <div className="w-6 bg-neutral-700 rounded-xl overflow-hidden border border-white/5 flex flex-col-reverse"
        style={{ height: "min(560px, 70vh)" }}>
        <div className="bg-gradient-to-t from-gray-100 to-white rounded-b-xl transition-all duration-500 ease-out"
          style={{ height: `${flipped ? 100 - whitePct : whitePct}%` }} />
      </div>
      <span className="font-mono text-[11px] text-gray-500">{fmtEval(cp)}</span>
    </div>
  );
}

function MoveListPanel({ moves }: { moves: MoveRecord[] }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => { ref.current?.scrollTo(0, ref.current.scrollHeight); }, [moves]);
  if (moves.length === 0) return <p className="text-gray-600 text-xs italic">No moves yet</p>;
  return (
    <div ref={ref} className="grid grid-cols-[28px_1fr_1fr] gap-x-1 gap-y-0.5 max-h-40 overflow-y-auto font-mono text-xs">
      {Array.from({ length: Math.ceil(moves.length / 2) }, (_, i) => (
        <Fragment key={i}>
          <span className="text-gray-600 text-right pr-1">{i + 1}.</span>
          <span className={`px-1.5 py-0.5 rounded ${i * 2 === moves.length - 1 ? "bg-accent text-white" : "text-gray-400 hover:bg-surface-card-hover"}`}>
            {moves[i * 2].san}
          </span>
          {i * 2 + 1 < moves.length ? (
            <span className={`px-1.5 py-0.5 rounded ${i * 2 + 1 === moves.length - 1 ? "bg-accent text-white" : "text-gray-400 hover:bg-surface-card-hover"}`}>
              {moves[i * 2 + 1].san}
            </span>
          ) : <span />}
        </Fragment>
      ))}
    </div>
  );
}

function InfoItem({ label, value, mono, color }: {
  label: string; value: string; mono?: boolean; color?: string;
}) {
  return (
    <div className="flex flex-col gap-0.5">
      <span className="text-[10px] uppercase tracking-wider text-gray-600">{label}</span>
      <span className={`text-sm font-semibold ${color || "text-white"} ${mono ? "font-mono" : ""}`}>{value}</span>
    </div>
  );
}

/* ═══ Helpers ═══ */
function fmtEval(cp: number): string {
  if (Math.abs(cp) >= 10000) return cp > 0 ? "#" : "-#";
  return (cp >= 0 ? "+" : "") + (cp / 100).toFixed(1);
}
function fmtNum(n: number): string {
  if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + "K";
  return String(n);
}
