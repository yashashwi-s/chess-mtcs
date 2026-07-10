.PHONY: pretrain annotate eval play play-web clean

# ─── Training ─── #

pretrain:
	mamba run -n chess python -u pretrain.py --pgn data/all_games_large.pgn --epochs 50 --elo-every 10

pretrain-data:
	mamba run -n chess python -u pretrain.py --load-data data/annotated.npz --epochs 100 --elo-every 10 --batch-size 512

pretrain-resume:
	mamba run -n chess python -u pretrain.py --load-data data/annotated.npz --epochs 100 --elo-every 10 --resume

# ─── Data Generation ─── #

annotate:
	mamba run -n chess python -m ml.stockfish_annotator --pgn data/all_games_large.pgn --output data/annotated.npz --depth 16

annotate-all:
	mamba run -n chess python -m ml.stockfish_annotator --pgn-dir data/ --output data/annotated_all.npz --depth 16 --sample-rate 0.7

annotate-deep:
	mamba run -n chess python -m ml.stockfish_annotator --pgn data/all_games_large.pgn --output data/annotated_deep.npz --depth 20

# ─── Evaluation ─── #

eval:
	mamba run -n chess python -m ml.elo_estimator --games 20

eval-search:
	mamba run -n chess python -m ml.elo_estimator --games 20 --search

eval-full:
	mamba run -n chess python -m ml.elo_estimator --games 50 --search --time 3.0

# ─── Play ─── #

play:
	mamba run -n chess python play.py

play-web:
	mamba run -n chess python web/server.py

# Start both API backend + Next.js UI (run in two terminals or use &)
play-ui:
	@echo "Starting API server on :8080 and Next.js on :3000..."
	@echo "Open http://localhost:3000"
	mamba run -n chess python web/server.py &
	cd web-ui && npm run dev

# ─── Utilities ─── #

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	find . -name .DS_Store -delete 2>/dev/null; true
