.PHONY: ml-server bridge go-engine frontend all

ml-server:
	mamba run -n chess python -m ml.server

bridge:
	mamba run -n chess python bridge/main.py

go-engine:
	export PATH="$$PATH:$$(/opt/homebrew/bin/go env GOPATH)/bin" && cd engine && /opt/homebrew/bin/go run main/main.go

frontend-install:
	cd frontend && npm install

frontend-dev:
	cd frontend && npm run dev

all:
	@echo "To run the full system, open 4 terminals and run:"
	@echo "1. make ml-server"
	@echo "2. make bridge"
	@echo "3. make go-engine"
	@echo "4. make frontend-dev"
