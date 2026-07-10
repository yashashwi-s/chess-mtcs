/* ═══════════════════════════════════════════════════════════
   YashChessNet — Chess Web App
   Handles board rendering, move validation, engine API,
   eval bar, drag-and-drop, and Stockfish comparison.
   ═══════════════════════════════════════════════════════════ */

const PIECES = {
    'K': '♔', 'Q': '♕', 'R': '♖', 'B': '♗', 'N': '♘', 'P': '♙',
    'k': '♚', 'q': '♛', 'r': '♜', 'b': '♝', 'n': '♞', 'p': '♟',
};
const INITIAL_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const FILES = 'abcdefgh';
const API = '';

// ─── State ─── //
const G = {
    board: Array(64).fill(null),
    turn: 'w',
    castling: 'KQkq',
    enPassant: '-',
    halfmove: 0,
    fullmove: 1,
    moves: [],
    selected: null,
    legal: [],
    flipped: false,
    playerColor: 'w',
    thinking: false,
    pendingPromo: null,
    gameOver: false,
    lastMove: null,
};

// ─── Init ─── //
document.addEventListener('DOMContentLoaded', () => {
    buildBoard();
    newGame();
    checkConnection();
});

function buildBoard() {
    const el = document.getElementById('board');
    el.innerHTML = '';
    const coordsLeft = document.getElementById('coords-left');
    const coordsTop = document.getElementById('coords-top');
    coordsLeft.innerHTML = '';
    coordsTop.innerHTML = '';

    for (let r = 0; r < 8; r++) {
        const rank = G.flipped ? (r + 1) : (8 - r);
        const s = document.createElement('span');
        s.textContent = rank;
        coordsLeft.appendChild(s);
    }
    for (let c = 0; c < 8; c++) {
        const file = G.flipped ? FILES[7 - c] : FILES[c];
        const s = document.createElement('span');
        s.textContent = file;
        coordsTop.appendChild(s);
    }

    for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 8; c++) {
            const sq = document.createElement('div');
            const dr = G.flipped ? (7 - r) : r;
            const dc = G.flipped ? (7 - c) : c;
            const idx = dr * 8 + dc;
            const light = (r + c) % 2 === 0;
            sq.className = `square ${light ? 'light' : 'dark'}`;
            sq.dataset.sq = idx;
            sq.addEventListener('mousedown', onMouseDown);
            el.appendChild(sq);
        }
    }
}

// ─── Game ─── //
function newGame() {
    G.playerColor = document.getElementById('color-select').value === 'white' ? 'w' : 'b';
    G.flipped = G.playerColor === 'b';
    G.moves = [];
    G.selected = null;
    G.legal = [];
    G.gameOver = false;
    G.lastMove = null;
    G.thinking = false;
    G.pendingPromo = null;
    loadFEN(INITIAL_FEN);
    buildBoard();
    render();
    updateMoves();
    setStatus('Your move');
    document.getElementById('gameover-overlay').classList.add('hidden');
    if (G.playerColor === 'b') requestEngine();
}

// ─── FEN ─── //
function loadFEN(fen) {
    const [pos, turn, castling, ep, hm, fm] = fen.split(' ');
    G.board = Array(64).fill(null);
    let r = 0, c = 0;
    for (const ch of pos) {
        if (ch === '/') { r++; c = 0; }
        else if (ch >= '1' && ch <= '8') c += parseInt(ch);
        else { G.board[r * 8 + c] = ch; c++; }
    }
    G.turn = turn || 'w';
    G.castling = castling || '-';
    G.enPassant = ep || '-';
    G.halfmove = parseInt(hm || '0');
    G.fullmove = parseInt(fm || '1');
}

function toFEN() {
    let fen = '';
    for (let r = 0; r < 8; r++) {
        let empty = 0;
        for (let c = 0; c < 8; c++) {
            const p = G.board[r * 8 + c];
            if (p) { if (empty) { fen += empty; empty = 0; } fen += p; }
            else empty++;
        }
        if (empty) fen += empty;
        if (r < 7) fen += '/';
    }
    return `${fen} ${G.turn} ${G.castling || '-'} ${G.enPassant || '-'} ${G.halfmove} ${G.fullmove}`;
}

// ─── Pseudo-legal moves ─── //
function getMoves(sq) {
    const p = G.board[sq];
    if (!p) return [];
    const white = p === p.toUpperCase();
    if ((G.turn === 'w') !== white) return [];
    const r = sq >> 3, f = sq & 7;
    const moves = [];
    const type = p.toLowerCase();

    const tryAdd = (tr, tf) => {
        if (tr < 0 || tr > 7 || tf < 0 || tf > 7) return false;
        const ti = tr * 8 + tf;
        const t = G.board[ti];
        if (t && (t === t.toUpperCase()) === white) return false;
        moves.push(ti);
        return !t;
    };

    if (type === 'p') {
        const dir = white ? -1 : 1;
        const start = white ? 6 : 1;
        const fwd = r + dir;
        if (fwd >= 0 && fwd <= 7 && !G.board[fwd * 8 + f]) {
            moves.push(fwd * 8 + f);
            if (r === start && !G.board[(r + 2 * dir) * 8 + f])
                moves.push((r + 2 * dir) * 8 + f);
        }
        for (const df of [-1, 1]) {
            const cf = f + df;
            if (cf < 0 || cf > 7 || fwd < 0 || fwd > 7) continue;
            const ti = fwd * 8 + cf;
            const t = G.board[ti];
            if (t && (t === t.toUpperCase()) !== white) moves.push(ti);
            if (G.enPassant !== '-') {
                const epf = FILES.indexOf(G.enPassant[0]);
                const epr = 8 - parseInt(G.enPassant[1]);
                if (fwd === epr && cf === epf) moves.push(ti);
            }
        }
    } else if (type === 'n') {
        for (const [dr, dc] of [[-2,-1],[-2,1],[-1,-2],[-1,2],[1,-2],[1,2],[2,-1],[2,1]])
            tryAdd(r + dr, f + dc);
    } else if (type === 'b' || type === 'q') {
        for (const [dr, dc] of [[-1,-1],[-1,1],[1,-1],[1,1]])
            for (let i = 1; i < 8; i++) if (!tryAdd(r + dr*i, f + dc*i)) break;
    }
    if (type === 'r' || type === 'q') {
        for (const [dr, dc] of [[-1,0],[1,0],[0,-1],[0,1]])
            for (let i = 1; i < 8; i++) if (!tryAdd(r + dr*i, f + dc*i)) break;
    }
    if (type === 'k') {
        for (const [dr, dc] of [[-1,-1],[-1,0],[-1,1],[0,-1],[0,1],[1,-1],[1,0],[1,1]])
            tryAdd(r + dr, f + dc);
        if (white && r === 7 && f === 4) {
            if (G.castling.includes('K') && !G.board[63-2] && !G.board[63-1]) moves.push(62);
            if (G.castling.includes('Q') && !G.board[57] && !G.board[58] && !G.board[59]) moves.push(58);
        } else if (!white && r === 0 && f === 4) {
            if (G.castling.includes('k') && !G.board[5] && !G.board[6]) moves.push(6);
            if (G.castling.includes('q') && !G.board[1] && !G.board[2] && !G.board[3]) moves.push(2);
        }
    }
    return moves;
}

function sqName(i) { return FILES[i & 7] + (8 - (i >> 3)); }
function sqIdx(s) { return (8 - parseInt(s[1])) * 8 + FILES.indexOf(s[0]); }

// ─── Make Move ─── //
function makeMove(from, to, promo) {
    const p = G.board[from];
    if (!p) return false;
    const white = p === p.toUpperCase();
    const type = p.toLowerCase();
    let uci = sqName(from) + sqName(to);

    if (type === 'p' && (to >> 3) === (white ? 0 : 7)) {
        if (!promo) { G.pendingPromo = { from, to }; showPromo(white); return false; }
        uci += promo;
    }

    const captured = G.board[to];
    G.board[to] = promo ? (white ? promo.toUpperCase() : promo) : p;
    G.board[from] = null;

    // En passant capture
    if (type === 'p' && G.enPassant !== '-' && to === sqIdx(G.enPassant))
        G.board[white ? to + 8 : to - 8] = null;

    // Update en passant
    G.enPassant = (type === 'p' && Math.abs(from - to) === 16) ? sqName((from + to) / 2) : '-';

    // Castling rook move
    if (type === 'k') {
        if (to - from === 2) { G.board[to - 1] = G.board[to + 1]; G.board[to + 1] = null; }
        if (from - to === 2) { G.board[to + 1] = G.board[to - 2]; G.board[to - 2] = null; }
        if (white) G.castling = G.castling.replace(/[KQ]/g, '');
        else G.castling = G.castling.replace(/[kq]/g, '');
    }
    if (type === 'r') {
        if (from === 63) G.castling = G.castling.replace('K', '');
        if (from === 56) G.castling = G.castling.replace('Q', '');
        if (from === 7) G.castling = G.castling.replace('k', '');
        if (from === 0) G.castling = G.castling.replace('q', '');
    }
    if (!G.castling) G.castling = '-';

    G.halfmove = (type === 'p' || captured) ? 0 : G.halfmove + 1;
    if (!white) G.fullmove++;
    G.turn = G.turn === 'w' ? 'b' : 'w';

    G.moves.push({ from, to, piece: p, captured, promo: promo || null, uci });
    G.lastMove = { from, to };
    G.selected = null;
    G.legal = [];
    render();
    updateMoves();
    return true;
}

function applyUCI(uci) {
    return makeMove(sqIdx(uci.substring(0, 2)), sqIdx(uci.substring(2, 4)),
                    uci.length > 4 ? uci[4] : null);
}

// ─── Interaction ─── //
let drag = null;

function onMouseDown(e) {
    if (G.gameOver || G.thinking) return;
    const sq = parseInt(e.currentTarget.dataset.sq);

    // If a piece is selected and this is a legal target — make the move
    if (G.selected !== null && G.legal.includes(sq)) {
        makeMove(G.selected, sq);
        if (!G.pendingPromo) { checkEnd(); if (!G.gameOver) requestEngine(); }
        return;
    }

    const p = G.board[sq];
    if (!p) { G.selected = null; G.legal = []; render(); return; }

    const white = p === p.toUpperCase();
    const mine = (white && G.playerColor === 'w') || (!white && G.playerColor === 'b');
    const myTurn = G.turn === G.playerColor;

    if (mine && myTurn) {
        G.selected = sq;
        G.legal = getMoves(sq);
        render();

        // Start drag
        const pieceEl = e.currentTarget.querySelector('.piece');
        if (pieceEl) {
            drag = { el: pieceEl.cloneNode(true), from: sq };
            drag.el.classList.add('dragging');
            document.body.appendChild(drag.el);
            moveDrag(e);
            document.addEventListener('mousemove', moveDrag);
            document.addEventListener('mouseup', endDrag);
        }
    } else {
        G.selected = null;
        G.legal = [];
        render();
    }
}

function moveDrag(e) {
    if (!drag) return;
    drag.el.style.left = (e.clientX - 32) + 'px';
    drag.el.style.top = (e.clientY - 32) + 'px';
}

function endDrag(e) {
    if (!drag) return;
    document.removeEventListener('mousemove', moveDrag);
    document.removeEventListener('mouseup', endDrag);
    drag.el.remove();

    const target = document.elementFromPoint(e.clientX, e.clientY);
    const sqEl = target?.closest('.square');
    if (sqEl) {
        const to = parseInt(sqEl.dataset.sq);
        if (G.legal.includes(to)) {
            makeMove(drag.from, to);
            if (!G.pendingPromo) { checkEnd(); if (!G.gameOver) requestEngine(); }
        }
    }
    drag = null;
    G.selected = null;
    G.legal = [];
    render();
}

// ─── Promotion ─── //
function showPromo(white) {
    const overlay = document.getElementById('promo-overlay');
    const container = document.getElementById('promo-pieces');
    overlay.classList.remove('hidden');
    container.innerHTML = '';
    const pieces = white ? ['Q','R','B','N'] : ['q','r','b','n'];
    for (const pc of pieces) {
        const el = document.createElement('div');
        el.className = 'promo-piece';
        el.textContent = PIECES[pc];
        el.onclick = () => {
            overlay.classList.add('hidden');
            const pp = G.pendingPromo;
            G.pendingPromo = null;
            makeMove(pp.from, pp.to, pc.toLowerCase());
            checkEnd();
            if (!G.gameOver) requestEngine();
        };
        container.appendChild(el);
    }
}

// ─── Render ─── //
function render() {
    const squares = document.querySelectorAll('#board .square');
    squares.forEach(sq => {
        const idx = parseInt(sq.dataset.sq);
        sq.classList.remove('highlight', 'selected', 'legal', 'legal-capture');

        const old = sq.querySelector('.piece');
        if (old) old.remove();

        if (G.lastMove && (idx === G.lastMove.from || idx === G.lastMove.to))
            sq.classList.add('highlight');
        if (idx === G.selected) sq.classList.add('selected');
        if (G.legal.includes(idx))
            sq.classList.add(G.board[idx] ? 'legal-capture' : 'legal');

        const p = G.board[idx];
        if (p) {
            const span = document.createElement('span');
            span.className = 'piece';
            span.textContent = PIECES[p];
            sq.appendChild(span);
        }
    });
}

// ─── Move List ─── //
function updateMoves() {
    const el = document.getElementById('move-list');
    el.innerHTML = '';
    for (let i = 0; i < G.moves.length; i += 2) {
        const n = document.createElement('span');
        n.className = 'move-number';
        n.textContent = (i / 2 + 1) + '.';
        el.appendChild(n);

        const w = document.createElement('span');
        w.className = 'move-entry' + (i === G.moves.length - 1 ? ' current' : '');
        w.textContent = G.moves[i].uci;
        el.appendChild(w);

        if (i + 1 < G.moves.length) {
            const b = document.createElement('span');
            b.className = 'move-entry' + (i + 1 === G.moves.length - 1 ? ' current' : '');
            b.textContent = G.moves[i + 1].uci;
            el.appendChild(b);
        } else {
            el.appendChild(document.createElement('span'));
        }
    }
    el.scrollTop = el.scrollHeight;
}

// ─── Engine ─── //
async function requestEngine() {
    if (G.gameOver) return;
    G.thinking = true;
    document.getElementById('engine-thinking').classList.remove('hidden');
    setStatus('Engine thinking…');

    const timeLimit = parseFloat(document.getElementById('time-select').value) || 10;

    try {
        const resp = await fetch(`${API}/api/move`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ fen: toFEN(), time_limit: timeLimit }),
        });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const d = await resp.json();
        if (d.error) throw new Error(d.error);

        document.getElementById('engine-depth').textContent = d.depth || '—';
        document.getElementById('engine-nodes').textContent = fmtNum(d.nodes);
        document.getElementById('engine-time').textContent = d.time_ms ? `${(d.time_ms/1000).toFixed(1)}s` : '—';
        document.getElementById('engine-eval').textContent = fmtEval(d.score_cp);

        if (d.stockfish_move) {
            document.getElementById('sf-move').textContent = d.stockfish_move;
            document.getElementById('sf-eval').textContent = fmtEval(d.stockfish_score_cp);
            const agree = d.move === d.stockfish_move;
            const el = document.getElementById('sf-agree');
            el.textContent = agree ? '✓ Yes' : '✗ No';
            el.style.color = agree ? 'var(--success)' : 'var(--danger)';
        }

        if (d.move) { applyUCI(d.move); updateEval(d.score_cp); checkEnd(); }
    } catch (err) {
        console.error(err);
        setStatus('Engine error: ' + err.message);
    }

    G.thinking = false;
    document.getElementById('engine-thinking').classList.add('hidden');
    if (!G.gameOver) setStatus('Your move');
}

// ─── Eval Bar ─── //
function updateEval(cp) {
    const clamped = Math.max(-1000, Math.min(1000, cp || 0));
    const pct = Math.max(3, Math.min(97, 50 + (clamped / 1000) * 45));
    document.getElementById('eval-white').style.height = pct + '%';
    document.getElementById('eval-label').textContent = fmtEval(cp);
}

// ─── Game End ─── //
function checkEnd() {
    let hasMoves = false;
    for (let i = 0; i < 64 && !hasMoves; i++) {
        const p = G.board[i];
        if (!p) continue;
        if ((G.turn === 'w') !== (p === p.toUpperCase())) continue;
        if (getMoves(i).length > 0) hasMoves = true;
    }
    if (!hasMoves || G.halfmove >= 100) {
        G.gameOver = true;
        document.getElementById('gameover-title').textContent = G.halfmove >= 100 ? 'Draw' : 'Game Over';
        document.getElementById('gameover-msg').textContent = G.halfmove >= 100 ? '50-move rule' : 'No more moves';
        document.getElementById('gameover-overlay').classList.remove('hidden');
        setStatus('Game over');
    }
}

// ─── Utilities ─── //
function flipBoard() { G.flipped = !G.flipped; buildBoard(); render(); }
function setStatus(t) { document.getElementById('status-bar').textContent = t; }

function fmtEval(cp) {
    if (cp == null) return '—';
    if (Math.abs(cp) >= 10000) return cp > 0 ? '#' : '-#';
    return (cp >= 0 ? '+' : '') + (cp / 100).toFixed(1);
}

function fmtNum(n) {
    if (!n) return '—';
    if (n >= 1e6) return (n / 1e6).toFixed(1) + 'M';
    if (n >= 1e3) return (n / 1e3).toFixed(1) + 'K';
    return '' + n;
}

async function checkConnection() {
    try {
        const r = await fetch(`${API}/api/status`);
        document.getElementById('connection-dot').className = r.ok ? 'status-dot online' : 'status-dot offline';
    } catch {
        document.getElementById('connection-dot').className = 'status-dot offline';
    }
}
