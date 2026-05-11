"""
FastAPI Bridge — WebSocket relay between Go engine and frontend,
plus training stats proxy from ML server.
"""
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
import asyncio
import json
import grpc

app = FastAPI()

# Allow CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Store connected clients and active games
connected_clients = set()
active_games = {}  # worker_id -> game_state


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    connected_clients.add(websocket)
    # Send all current games on connection
    await websocket.send_json({"type": "init", "games": active_games})
    try:
        while True:
            await websocket.receive_text()
    except Exception:
        connected_clients.discard(websocket)


@app.post("/update")
async def update_state(state: dict):
    worker_id = state.get("worker_id", "default")
    active_games[worker_id] = state

    # Broadcast to all clients
    msg = {"type": "update", "worker_id": worker_id, "state": state}
    dead_clients = set()
    for client in connected_clients:
        try:
            await client.send_json(msg)
        except Exception:
            dead_clients.add(client)
    connected_clients.difference_update(dead_clients)

    return {"status": "ok"}


@app.get("/stats")
async def get_stats():
    """Query ML server for training stats via gRPC."""
    try:
        import protos.alphazero_pb2 as alphazero_pb2
        import protos.alphazero_pb2_grpc as alphazero_pb2_grpc

        channel = grpc.insecure_channel("localhost:50051")
        stub = alphazero_pb2_grpc.AlphaZeroServiceStub(channel)
        response = stub.GetTrainingStats(alphazero_pb2.StatsRequest())
        channel.close()

        return {
            "total_games": response.total_games,
            "total_examples": response.total_examples,
            "latest_loss": response.latest_loss,
            "training_iterations": response.training_iterations,
            "estimated_elo": response.estimated_elo,
            "hours_trained": response.hours_trained,
        }
    except Exception as e:
        return {
            "total_games": 0,
            "total_examples": 0,
            "latest_loss": 0,
            "training_iterations": 0,
            "estimated_elo": 0,
            "hours_trained": 0,
            "error": str(e),
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
