FROM golang:1.22-bookworm AS go-builder

WORKDIR /app
COPY engine/ engine/
RUN cd engine && go build -o /alphazero_engine main/main.go

# ─── Runtime ───
FROM python:3.11-slim-bookworm

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    protobuf-compiler && \
    rm -rf /var/lib/apt/lists/*

# Python deps
RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu \
    grpcio grpcio-tools protobuf numpy python-chess

# Copy Go binary
COPY --from=go-builder /alphazero_engine /usr/local/bin/alphazero_engine

# Copy project
COPY protos/ protos/
COPY ml/ ml/

# Regenerate proto stubs
RUN python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. protos/alphazero.proto

# Create checkpoints dir
RUN mkdir -p ml/checkpoints

COPY run_docker.sh .
RUN chmod +x run_docker.sh

CMD ["./run_docker.sh"]
