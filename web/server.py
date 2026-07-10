"""
Chess Web Server — API backend for the play-against-engine web UI.

Serves the web interface and handles:
  - Engine move requests (with alpha-beta search)
  - Position evaluation (for eval bar)
  - Stockfish comparison moves
  - Watch mode (engine vs Stockfish auto-play)

Usage:
    python web/server.py
    # Then open http://localhost:8080
"""
import os
import sys
import json
import time
import threading

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess
import chess.engine
import torch
import numpy as np

from http.server import HTTPServer, SimpleHTTPRequestHandler
from socketserver import ThreadingMixIn
from urllib.parse import urlparse, parse_qs


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    """Handle requests in separate threads so long engine searches don't block."""
    daemon_threads = True

from ml.model import ChessNet, get_inference_device
from ml.chess_logic import ChessGame
from ml.alpha_beta import AlphaBetaSearch

# ─── Globals ─── #
model = None
device = None
search_engine = None
stockfish_engine = None
WEB_DIR = os.path.dirname(os.path.abspath(__file__))


def init_engine(checkpoint_path="ml/checkpoints/model_latest.pt",
                blocks=15, channels=128):
    """Initialize the neural network and search engine."""
    global model, device, search_engine

    device = get_inference_device()
    model = ChessNet(num_res_blocks=blocks, num_hidden=channels).to(device)

    if os.path.exists(checkpoint_path):
        try:
            model.load_state_dict(torch.load(checkpoint_path, map_location=device,
                                             weights_only=True))
            print(f"✓ Loaded {checkpoint_path}")
        except RuntimeError:
            print(f"⚠ Checkpoint incompatible, using random weights")
    else:
        print(f"⚠ No checkpoint at {checkpoint_path}, using random weights")

    model.eval()
    search_engine = AlphaBetaSearch(model, device, max_time=5.0)


def init_stockfish():
    """Initialize Stockfish for comparison."""
    global stockfish_engine
    try:
        from ml.stockfish_annotator import find_stockfish
        sf_path = find_stockfish()
        if sf_path:
            stockfish_engine = chess.engine.SimpleEngine.popen_uci(sf_path)
            print(f"✓ Stockfish loaded: {sf_path}")
        else:
            print("⚠ Stockfish not found")
    except Exception as e:
        print(f"⚠ Stockfish init failed: {e}")


class ChessAPIHandler(SimpleHTTPRequestHandler):
    """HTTP handler for chess API + static file serving."""

    def do_GET(self):
        parsed = urlparse(self.path)

        if parsed.path == '/api/status':
            self._send_json({'status': 'ok', 'engine': 'YashChessNet'})

        elif parsed.path == '/api/evaluate':
            params = parse_qs(parsed.query)
            fen = params.get('fen', [''])[0]
            if not fen:
                self._send_json({'error': 'No FEN provided'}, 400)
                return
            try:
                board = chess.Board(fen)
                eval_info = search_engine.get_eval_for_display(board)
                self._send_json(eval_info)
            except Exception as e:
                self._send_json({'error': str(e)}, 500)

        elif parsed.path == '/api/stockfish':
            params = parse_qs(parsed.query)
            fen = params.get('fen', [''])[0]
            depth = int(params.get('depth', ['10'])[0])
            if not fen or not stockfish_engine:
                self._send_json({'error': 'No FEN or Stockfish unavailable'}, 400)
                return
            try:
                board = chess.Board(fen)
                result = stockfish_engine.analyse(board, chess.engine.Limit(depth=depth))
                sf_move = result.get("pv", [None])[0]
                score = result.get("score")
                cp = 0
                if score:
                    pov = score.white()
                    if pov.is_mate():
                        cp = 10000 if pov.mate() > 0 else -10000
                    else:
                        cp = pov.score() or 0
                self._send_json({
                    'best_move': sf_move.uci() if sf_move else None,
                    'score_cp': cp,
                    'depth': depth,
                })
            except Exception as e:
                self._send_json({'error': str(e)}, 500)

        else:
            # Serve static files from web directory
            if parsed.path == '/':
                self.path = '/index.html'
            # Resolve relative to web directory
            file_path = os.path.join(WEB_DIR, self.path.lstrip('/'))
            if os.path.isfile(file_path):
                self._serve_file(file_path)
            else:
                self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        content_len = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(content_len).decode('utf-8') if content_len else '{}'

        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            self._send_json({'error': 'Invalid JSON'}, 400)
            return

        if parsed.path == '/api/move':
            fen = data.get('fen', '')
            time_limit = min(data.get('time_limit', 3.0), 30.0)  # Cap at 30s
            if not fen:
                self._send_json({'error': 'No FEN provided'}, 400)
                return
            try:
                board = chess.Board(fen)
                info = search_engine.search(board, max_depth=64,
                                            time_limit=time_limit)
                result = {
                    'move': info.best_move.uci() if info.best_move else None,
                    'score_cp': int(info.score * 300),
                    'depth': info.depth,
                    'nodes': info.nodes,
                    'time_ms': info.time_ms,
                }

                # Also get Stockfish's move for comparison
                if stockfish_engine:
                    try:
                        sf_result = stockfish_engine.analyse(
                            board, chess.engine.Limit(depth=12))
                        sf_move = sf_result.get("pv", [None])[0]
                        sf_score = sf_result.get("score")
                        sf_cp = 0
                        if sf_score:
                            pov = sf_score.white()
                            if pov.is_mate():
                                sf_cp = 10000 if pov.mate() > 0 else -10000
                            else:
                                sf_cp = pov.score() or 0
                        result['stockfish_move'] = sf_move.uci() if sf_move else None
                        result['stockfish_score_cp'] = sf_cp
                    except Exception:
                        pass

                self._send_json(result)
            except Exception as e:
                self._send_json({'error': str(e)}, 500)

        elif parsed.path == '/api/watch_move':
            # For watch mode: get both engine moves
            fen = data.get('fen', '')
            player = data.get('player', 'engine')  # 'engine' or 'stockfish'
            if not fen:
                self._send_json({'error': 'No FEN'}, 400)
                return
            try:
                board = chess.Board(fen)
                if player == 'stockfish' and stockfish_engine:
                    result = stockfish_engine.play(board,
                                                   chess.engine.Limit(depth=8))
                    self._send_json({
                        'move': result.move.uci() if result.move else None,
                        'player': 'stockfish'
                    })
                else:
                    info = search_engine.search(board, max_depth=64,
                                                time_limit=2.0)
                    self._send_json({
                        'move': info.best_move.uci() if info.best_move else None,
                        'player': 'engine',
                        'score_cp': int(info.score * 300),
                    })
            except Exception as e:
                self._send_json({'error': str(e)}, 500)

        else:
            self.send_error(404)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

    def _send_json(self, data, status=200):
        response = json.dumps(data).encode('utf-8')
        try:
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', len(response))
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(response)
        except (ConnectionError, BrokenPipeError):
            # Client disconnected before we could send the response
            pass

    def _serve_file(self, filepath):
        ext = os.path.splitext(filepath)[1]
        content_types = {
            '.html': 'text/html',
            '.css': 'text/css',
            '.js': 'application/javascript',
            '.png': 'image/png',
            '.svg': 'image/svg+xml',
            '.ico': 'image/x-icon',
            '.json': 'application/json',
        }
        ct = content_types.get(ext, 'application/octet-stream')

        with open(filepath, 'rb') as f:
            content = f.read()

        self.send_response(200)
        self.send_header('Content-Type', ct)
        self.send_header('Content-Length', len(content))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format, *args):
        """Suppress default logging for cleaner output."""
        pass


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Chess Web UI Server")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--checkpoint", type=str,
                        default="ml/checkpoints/model_latest.pt")
    parser.add_argument("--blocks", type=int, default=15)
    parser.add_argument("--channels", type=int, default=128)
    args = parser.parse_args()

    print("═══════════════════════════════════════")
    print("  YashChessNet — Web Interface")
    print("═══════════════════════════════════════")

    init_engine(args.checkpoint, args.blocks, args.channels)
    init_stockfish()

    server = ThreadingHTTPServer(('0.0.0.0', args.port), ChessAPIHandler)
    print(f"\n🌐 Open http://localhost:{args.port} in your browser")
    print("Press Ctrl+C to stop\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        if stockfish_engine:
            stockfish_engine.quit()
        server.shutdown()


if __name__ == "__main__":
    main()
