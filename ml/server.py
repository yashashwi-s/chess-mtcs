"""
AlphaZero ML Server — gRPC inference + background training + hourly Elo.
Prints live stats to terminal every 30 seconds.
"""
import os
import sys
import time
import threading
import grpc
from concurrent import futures
from collections import deque

import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import protos.alphazero_pb2 as alphazero_pb2
import protos.alphazero_pb2_grpc as alphazero_pb2_grpc
from ml.model import AlphaZeroNet, get_device
from ml.training import AlphaZeroDataset, train as train_model

CHECKPOINT_DIR = "ml/checkpoints"
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "model_latest.pt")
MIN_EXAMPLES_TO_TRAIN = 128
TRAIN_EVERY_N_GAMES = 5
TRAIN_EPOCHS = 3
MAX_REPLAY_BUFFER = 100_000
ELO_INTERVAL_SECONDS = 3600
ELO_NUM_GAMES = 30
ELO_SIMULATIONS = 50
STATS_INTERVAL_SECONDS = 30


class AlphaZeroServicer(alphazero_pb2_grpc.AlphaZeroServiceServicer):
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.model.eval()

        self.replay_buffer = deque(maxlen=MAX_REPLAY_BUFFER)
        self.total_games = 0
        self.total_examples = 0
        self.training_iterations = 0
        self.latest_loss = 0.0
        self.estimated_elo = 0.0
        self.hours_trained = 0
        self.games_since_last_train = 0
        self.start_time = time.time()
        self._training_in_progress = False

        self.model_lock = threading.Lock()
        self.buffer_lock = threading.Lock()

        self._start_stats_thread()
        self._start_elo_thread()

    # ─── Prediction RPCs ─── #

    def Predict(self, request, context):
        state = np.array(request.state).reshape(1, 18, 8, 8).astype(np.float32)
        state_tensor = torch.from_numpy(state).to(self.device)

        with self.model_lock:
            self.model.eval()
            with torch.no_grad():
                policy, value = self.model(state_tensor)
                policy = torch.softmax(policy, dim=1).cpu().numpy().flatten()
                value = value.cpu().numpy().flatten()[0]

        return alphazero_pb2.PredictResponse(policy=policy.tolist(), value=float(value))

    def PredictBatch(self, request, context):
        n = len(request.requests)
        if n == 0:
            return alphazero_pb2.PredictBatchResponse(responses=[])

        states = np.empty((n, 18, 8, 8), dtype=np.float32)
        for i, req in enumerate(request.requests):
            states[i] = np.array(req.state, dtype=np.float32).reshape(18, 8, 8)

        state_tensor = torch.from_numpy(states).to(self.device)

        with self.model_lock:
            self.model.eval()
            with torch.no_grad():
                policies, values = self.model(state_tensor)
                policies = torch.softmax(policies, dim=1).cpu().numpy()
                values = values.cpu().numpy().flatten()

        responses = []
        for i in range(n):
            responses.append(alphazero_pb2.PredictResponse(
                policy=policies[i].tolist(), value=float(values[i])))

        return alphazero_pb2.PredictBatchResponse(responses=responses)

    # ─── Training Data ─── #

    def SubmitGame(self, request, context):
        examples = []
        for ex in request.examples:
            state = np.array(ex.state, dtype=np.float32).reshape(18, 8, 8)
            policy = np.array(ex.policy, dtype=np.float32)
            examples.append((state, policy, ex.value))

        with self.buffer_lock:
            self.replay_buffer.extend(examples)
            self.total_games += 1
            self.total_examples += len(examples)
            self.games_since_last_train += 1

        if (self.games_since_last_train >= TRAIN_EVERY_N_GAMES and
                len(self.replay_buffer) >= MIN_EXAMPLES_TO_TRAIN and
                not self._training_in_progress):
            threading.Thread(target=self._train_iteration, daemon=True).start()

        return alphazero_pb2.SubmitGameResponse(
            total_games=self.total_games,
            total_examples=self.total_examples,
        )

    def GetTrainingStats(self, request, context):
        return alphazero_pb2.TrainingStats(
            total_games=self.total_games,
            total_examples=self.total_examples,
            latest_loss=self.latest_loss,
            training_iterations=self.training_iterations,
            estimated_elo=self.estimated_elo,
            hours_trained=self.hours_trained,
        )

    # ─── Background Training ─── #

    def _train_iteration(self):
        self._training_in_progress = True
        try:
            with self.buffer_lock:
                if len(self.replay_buffer) < MIN_EXAMPLES_TO_TRAIN:
                    return
                data = list(self.replay_buffer)
                self.games_since_last_train = 0

            print(f"\n{'='*60}")
            print(f"[TRAIN] Iteration {self.training_iterations + 1} — "
                  f"{len(data)} examples")
            print(f"{'='*60}")

            dataset = AlphaZeroDataset(data)

            with self.model_lock:
                self.model.train()
                loss = train_model(self.model, dataset, epochs=TRAIN_EPOCHS)
                self.model.eval()

            self.latest_loss = loss
            self.training_iterations += 1
            self._save_checkpoint()
        finally:
            self._training_in_progress = False

    def _save_checkpoint(self):
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        with self.model_lock:
            torch.save(self.model.state_dict(), CHECKPOINT_PATH)
            numbered = os.path.join(
                CHECKPOINT_DIR, f"model_iter{self.training_iterations:04d}.pt")
            torch.save(self.model.state_dict(), numbered)
        print(f"[SAVE] {CHECKPOINT_PATH} + {numbered}")

    # ─── Stats Printer ─── #

    def _start_stats_thread(self):
        def stats_loop():
            while True:
                time.sleep(STATS_INTERVAL_SECONDS)
                elapsed = time.time() - self.start_time
                hrs = int(elapsed // 3600)
                mins = int((elapsed % 3600) // 60)
                secs = int(elapsed % 60)
                self.hours_trained = hrs

                gps = self.total_games / elapsed if elapsed > 0 else 0
                eps = self.total_examples / elapsed if elapsed > 0 else 0

                status = "TRAINING" if self._training_in_progress else "COLLECTING"

                print(f"\n┌─────────────────────────────────────────────┐")
                print(f"│  AlphaZero Stats   [{hrs:02d}:{mins:02d}:{secs:02d} elapsed]")
                print(f"├─────────────────────────────────────────────┤")
                print(f"│  Games:     {self.total_games:>8}  ({gps:.1f}/s)")
                print(f"│  Examples:  {self.total_examples:>8}  ({eps:.0f}/s)")
                print(f"│  Buffer:    {len(self.replay_buffer):>8}/{MAX_REPLAY_BUFFER}")
                print(f"│  Iters:     {self.training_iterations:>8}")
                print(f"│  Loss:      {self.latest_loss:>8.4f}")
                print(f"│  Elo:       {self.estimated_elo:>8.0f}")
                print(f"│  Status:    {status:>8}")
                print(f"└─────────────────────────────────────────────┘")

        t = threading.Thread(target=stats_loop, daemon=True)
        t.start()

    # ─── Elo Estimation ─── #

    def _start_elo_thread(self):
        def elo_loop():
            while True:
                time.sleep(ELO_INTERVAL_SECONDS)
                self.hours_trained = int((time.time() - self.start_time) / 3600)
                if self.training_iterations == 0:
                    print("[ELO] Skipping — no training yet.")
                    continue
                self._run_elo_estimation()

        t = threading.Thread(target=elo_loop, daemon=True)
        t.start()

    def _run_elo_estimation(self):
        print(f"\n[ELO] Running estimation (hour {self.hours_trained})...")
        try:
            from ml.elo_estimator import run_elo_estimation

            with self.model_lock:
                eval_model = AlphaZeroNet().to(self.device)
                eval_model.load_state_dict(self.model.state_dict())
                eval_model.eval()

            result = run_elo_estimation(
                eval_model, self.device,
                num_games=ELO_NUM_GAMES,
                simulations=ELO_SIMULATIONS,
                checkpoint_dir=CHECKPOINT_DIR,
            )
            self.estimated_elo = result['average_elo']
            print(f"[ELO] Estimated Elo: {self.estimated_elo}")
        except Exception as e:
            print(f"[ELO] Error: {e}")
            import traceback
            traceback.print_exc()


def serve():
    device = get_device()
    print(f"Device: {device}")

    model = AlphaZeroNet().to(device)

    if os.path.exists(CHECKPOINT_PATH):
        model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True))
        print(f"✓ Loaded {CHECKPOINT_PATH}")
    else:
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        print("✗ No checkpoint — random weights.")

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    servicer = AlphaZeroServicer(model, device)
    alphazero_pb2_grpc.add_AlphaZeroServiceServicer_to_server(servicer, server)

    server.add_insecure_port('[::]:50051')
    print("gRPC server on :50051")
    server.start()
    server.wait_for_termination()


if __name__ == '__main__':
    serve()
