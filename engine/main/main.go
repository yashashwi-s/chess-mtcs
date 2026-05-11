package main

import (
	"flag"
	"fmt"
	"log"
	"sync"
	"context"

	"chess/engine"
	pb "chess/engine/alphazero"

	"github.com/notnil/chess"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
)

type gameRecord struct {
	state  []float32
	policy []float32
	turn   bool
}

func runGame(workerID string, client pb.AlphaZeroServiceClient, wg *sync.WaitGroup) {
	defer wg.Done()
	m := engine.NewMCTS(client)

	for {
		game := engine.NewChessWrapper()
		var history []gameRecord
		moveNum := 0

		for !game.IsTerminal() && moveNum < 150 {
			stateTensor := game.GetStateTensor()
			isWhiteTurn := game.Game.Position().Turn() == chess.White

			temperature := 1.0
			if moveNum >= 20 {
				temperature = 0.05
			}

			bestMoveIdx, visitCounts := m.SearchWithTemperature(game, 25, temperature)

			policy := make([]float32, 4096)
			totalVisits := 0.0
			for _, v := range visitCounts {
				totalVisits += v
			}
			if totalVisits > 0 {
				for mv, v := range visitCounts {
					policy[mv] = float32(v / totalVisits)
				}
			}

			var bestMove *chess.Move
			for _, mv := range game.GetValidMoves() {
				if game.EncodeMove(mv) == bestMoveIdx {
					bestMove = mv
					break
				}
			}

			if bestMove == nil {
				break
			}

			history = append(history, gameRecord{
				state:  stateTensor,
				policy: policy,
				turn:   isWhiteTurn,
			})

			game.ApplyMove(bestMove)
			moveNum++
		}

		outcome := game.GetWinner()
		fmt.Printf("[%s] Game done: %d moves, outcome=%.0f\n", workerID, moveNum, outcome)

		if len(history) > 0 {
			submitTrainingData(client, workerID, history, outcome)
		}
	}
}

func submitTrainingData(client pb.AlphaZeroServiceClient, workerID string,
	history []gameRecord, outcome float64) {

	var examples []*pb.TrainingExample
	for _, rec := range history {
		value := float32(outcome)
		if !rec.turn {
			value = -value
		}
		examples = append(examples, &pb.TrainingExample{
			State:  rec.state,
			Policy: rec.policy,
			Value:  value,
		})
	}

	_, err := client.SubmitGame(context.Background(), &pb.SubmitGameRequest{
		Examples: examples,
		WorkerId: workerID,
	})
	if err != nil {
		fmt.Printf("[%s] Submit error: %v\n", workerID, err)
	}
}

func main() {
	numWorkers := flag.Int("n", 4, "Number of concurrent game workers")
	flag.Parse()

	conn, err := grpc.Dial("localhost:50051",
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithDefaultCallOptions(grpc.MaxCallRecvMsgSize(50*1024*1024)),
		grpc.WithDefaultCallOptions(grpc.MaxCallSendMsgSize(50*1024*1024)),
	)
	if err != nil {
		log.Fatalf("did not connect: %v", err)
	}
	defer conn.Close()
	client := pb.NewAlphaZeroServiceClient(conn)

	fmt.Printf("Starting %d workers (headless, max speed)...\n", *numWorkers)

	var wg sync.WaitGroup
	for i := 1; i <= *numWorkers; i++ {
		wg.Add(1)
		go runGame(fmt.Sprintf("W%d", i), client, &wg)
	}
	wg.Wait()
}
