package engine

import (
	"context"
	"math"
	"math/rand"

	"net/http"
	"bytes"
	"encoding/json"
	pb "chess/engine/alphazero"
)

func NotifyBridge(workerID string, board interface{}, policy []float32, value float32) {
	data := map[string]interface{}{
		"worker_id": workerID,
		"board":     board,
		"policy":    policy,
		"value":     value,
	}
	jsonData, _ := json.Marshal(data)
	http.Post("http://localhost:8000/update", "application/json", bytes.NewBuffer(jsonData))
}

type Node struct {
	Parent     *Node
	Children   map[int]*Node
	VisitCount int
	ValueSum   float64
	Prior      float64
	State      *ChessWrapper
	Move       int
}

func NewNode(state *ChessWrapper, move int, parent *Node, prior float64) *Node {
	return &Node{
		Parent:   parent,
		Children: make(map[int]*Node),
		State:    state,
		Move:     move,
		Prior:    prior,
	}
}

func (n *Node) IsLeaf() bool {
	return len(n.Children) == 0
}

type MCTS struct {
	Client    pb.AlphaZeroServiceClient
	rng       *rand.Rand
	BatchSize int
}

func NewMCTS(client pb.AlphaZeroServiceClient) *MCTS {
	return &MCTS{
		Client:    client,
		rng:       rand.New(rand.NewSource(rand.Int63())),
		BatchSize: 8,
	}
}

// Search uses leaf-parallel batched MCTS. Instead of 1 gRPC call per
// simulation, it collects up to BatchSize leaves with virtual loss,
// sends a single PredictBatch, then expands and backprops all at once.
func (m *MCTS) Search(state *ChessWrapper, numSimulations int) map[int]float64 {
	root := NewNode(state, -1, nil, 0)

	// Expand root with a single prediction
	m.expandSingle(root)
	m.addDirichletNoise(root, 0.25, 0.3)

	simsDone := 0
	for simsDone < numSimulations {
		batchN := m.BatchSize
		if batchN > numSimulations-simsDone {
			batchN = numSimulations - simsDone
		}

		type leafWork struct {
			node *Node
		}
		var toExpand []leafWork

		// Phase 1: Select batchN leaves
		for i := 0; i < batchN; i++ {
			node := root
			for !node.IsLeaf() {
				node = m.selectChild(node)
			}

			if node.State.IsTerminal() {
				// Terminal: backprop immediately, no network call needed
				m.backpropagate(node, node.State.GetWinner())
			} else {
				// Apply virtual loss so next selections avoid this leaf
				node.VisitCount++
				node.ValueSum -= 1.0
				toExpand = append(toExpand, leafWork{node})
			}
		}

		// Phase 2: Batch predict all non-terminal leaves
		if len(toExpand) > 0 {
			reqs := make([]*pb.PredictRequest, len(toExpand))
			for i, w := range toExpand {
				reqs[i] = &pb.PredictRequest{State: w.node.State.GetStateTensor()}
			}

			batchResp, err := m.Client.PredictBatch(
				context.Background(),
				&pb.PredictBatchRequest{Requests: reqs},
			)

			if err == nil && len(batchResp.Responses) == len(toExpand) {
				for i, w := range toExpand {
					// Undo virtual loss
					w.node.VisitCount--
					w.node.ValueSum += 1.0
					// Expand with batched prediction
					m.expandWithResponse(w.node, batchResp.Responses[i])
					m.backpropagate(w.node, float64(batchResp.Responses[i].Value))
				}
			} else {
				// Error — undo virtual losses
				for _, w := range toExpand {
					w.node.VisitCount--
					w.node.ValueSum += 1.0
				}
			}
		}

		simsDone += batchN
	}

	probs := make(map[int]float64)
	for move, child := range root.Children {
		probs[move] = float64(child.VisitCount)
	}
	return probs
}

// SearchWithTemperature runs batched MCTS and selects a move with temperature.
func (m *MCTS) SearchWithTemperature(state *ChessWrapper, numSimulations int, temperature float64) (int, map[int]float64) {
	visitCounts := m.Search(state, numSimulations)

	if temperature < 0.01 {
		bestIdx := -1
		bestVisits := -1.0
		for idx, visits := range visitCounts {
			if visits > bestVisits {
				bestVisits = visits
				bestIdx = idx
			}
		}
		return bestIdx, visitCounts
	}

	type moveProb struct {
		idx  int
		prob float64
	}
	var moves []moveProb
	totalWeighted := 0.0
	for idx, visits := range visitCounts {
		w := math.Pow(visits, 1.0/temperature)
		moves = append(moves, moveProb{idx, w})
		totalWeighted += w
	}

	r := m.rng.Float64() * totalWeighted
	cumulative := 0.0
	for _, mp := range moves {
		cumulative += mp.prob
		if r <= cumulative {
			return mp.idx, visitCounts
		}
	}
	if len(moves) > 0 {
		return moves[len(moves)-1].idx, visitCounts
	}
	return -1, visitCounts
}

// ─── Internal helpers ─── //

func (m *MCTS) addDirichletNoise(root *Node, epsilon, alpha float64) {
	if len(root.Children) == 0 {
		return
	}
	noise := make([]float64, len(root.Children))
	noiseSum := 0.0
	i := 0
	for range root.Children {
		g := m.sampleGamma(alpha)
		noise[i] = g
		noiseSum += g
		i++
	}
	if noiseSum > 0 {
		i = 0
		for _, child := range root.Children {
			child.Prior = (1-epsilon)*child.Prior + epsilon*(noise[i]/noiseSum)
			i++
		}
	}
}

func (m *MCTS) sampleGamma(alpha float64) float64 {
	if alpha < 1.0 {
		return m.sampleGamma(alpha+1.0) * math.Pow(m.rng.Float64(), 1.0/alpha)
	}
	d := alpha - 1.0/3.0
	c := 1.0 / math.Sqrt(9.0*d)
	for {
		var x, v float64
		for {
			x = m.rng.NormFloat64()
			v = 1.0 + c*x
			if v > 0 {
				break
			}
		}
		v = v * v * v
		u := m.rng.Float64()
		if u < 1.0-0.0331*(x*x)*(x*x) {
			return d * v
		}
		if math.Log(u) < 0.5*x*x+d*(1.0-v+math.Log(v)) {
			return d * v
		}
	}
}

func (m *MCTS) selectChild(n *Node) *Node {
	var bestChild *Node
	bestUCB := math.Inf(-1)
	for _, child := range n.Children {
		ucb := m.getUCB(n, child)
		if ucb > bestUCB {
			bestUCB = ucb
			bestChild = child
		}
	}
	return bestChild
}

func (m *MCTS) getUCB(parent, child *Node) float64 {
	c_puct := 1.41
	q := 0.0
	if child.VisitCount > 0 {
		q = child.ValueSum / float64(child.VisitCount)
	}
	u := c_puct * child.Prior * math.Sqrt(float64(parent.VisitCount)) / (1.0 + float64(child.VisitCount))
	return q + u
}

// expandSingle does a single Predict call — used only for the root node.
func (m *MCTS) expandSingle(n *Node) float64 {
	if n.State.IsTerminal() {
		return n.State.GetWinner()
	}
	tensor := n.State.GetStateTensor()
	resp, err := m.Client.Predict(context.Background(), &pb.PredictRequest{State: tensor})
	if err != nil {
		return 0.0
	}
	m.expandWithResponse(n, resp)
	return float64(resp.Value)
}

// expandWithResponse creates child nodes from a prediction response.
func (m *MCTS) expandWithResponse(n *Node, resp *pb.PredictResponse) {
	validMoves := n.State.GetValidMoves()
	policySum := 0.0
	for _, mv := range validMoves {
		idx := n.State.EncodeMove(mv)
		policySum += float64(resp.Policy[idx])
	}
	if policySum == 0 {
		policySum = 1.0
	}
	for _, mv := range validMoves {
		idx := n.State.EncodeMove(mv)
		prior := float64(resp.Policy[idx]) / policySum
		newGame := n.State.Game.Clone()
		newGame.Move(mv)
		n.Children[idx] = NewNode(&ChessWrapper{Game: newGame}, idx, n, prior)
	}
}

func (m *MCTS) backpropagate(n *Node, value float64) {
	for n != nil {
		n.VisitCount++
		n.ValueSum += value
		value = -value
		n = n.Parent
	}
}
