package engine

import (
	"fmt"
)

const Size = 8

type Othello struct {
	Board         [Size][Size]int8 // 1 for Black, -1 for White, 0 for Empty
	CurrentPlayer int8             // 1 or -1
}

func NewOthello() *Othello {
	g := &Othello{}
	g.Reset()
	return g
}

func (g *Othello) Reset() {
	for i := 0; i < Size; i++ {
		for j := 0; j < Size; j++ {
			g.Board[i][j] = 0
		}
	}
	center := Size / 2
	g.Board[center-1][center-1] = -1
	g.Board[center][center] = -1
	g.Board[center-1][center] = 1
	g.Board[center][center-1] = 1
	g.CurrentPlayer = 1
}

func (g *Othello) IsValidMove(r, c int, player int8) bool {
	if r < 0 || r >= Size || c < 0 || c >= Size || g.Board[r][c] != 0 {
		return false
	}
	dirs := [][2]int{{0, 1}, {0, -1}, {1, 0}, {-1, 0}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}}
	for _, d := range dirs {
		if g.wouldFlip(r, c, d[0], d[1], player) {
			return true
		}
	}
	return false
}

func (g *Othello) wouldFlip(r, c, dr, dc int, player int8) bool {
	nr, nc := r+dr, c+dc
	count := 0
	for nr >= 0 && nr < Size && nc >= 0 && nc < Size && g.Board[nr][nc] == -player {
		nr += dr
		nc += dc
		count++
	}
	if count > 0 && nr >= 0 && nr < Size && nc >= 0 && nc < Size && g.Board[nr][nc] == player {
		return true
	}
	return false
}

func (g *Othello) GetValidMoves(player int8) [][2]int {
	moves := make([][2]int, 0)
	for r := 0; r < Size; r++ {
		for c := 0; c < Size; c++ {
			if g.IsValidMove(r, c, player) {
				moves = append(moves, [2]int{r, c})
			}
		}
	}
	return moves
}

func (g *Othello) ApplyMove(r, c int) error {
	if !g.IsValidMove(r, c, g.CurrentPlayer) {
		return fmt.Errorf("invalid move: (%d, %d)", r, c)
	}

	g.Board[r][c] = g.CurrentPlayer
	dirs := [][2]int{{0, 1}, {0, -1}, {1, 0}, {-1, 0}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}}
	for _, d := range dirs {
		if g.wouldFlip(r, c, d[0], d[1], g.CurrentPlayer) {
			nr, nc := r+d[0], c+d[1]
			for g.Board[nr][nc] == -g.CurrentPlayer {
				g.Board[nr][nc] = g.CurrentPlayer
				nr += d[0]
				nc += d[1]
			}
		}
	}

	g.CurrentPlayer = -g.CurrentPlayer
	if len(g.GetValidMoves(g.CurrentPlayer)) == 0 {
		g.CurrentPlayer = -g.CurrentPlayer
	}
	return nil
}

func (g *Othello) IsTerminal() bool {
	return len(g.GetValidMoves(1)) == 0 && len(g.GetValidMoves(-1)) == 0
}

func (g *Othello) GetWinner() int8 {
	var score int32
	for i := 0; i < Size; i++ {
		for j := 0; j < Size; j++ {
			score += int32(g.Board[i][j])
		}
	}
	if score > 0 {
		return 1
	} else if score < 0 {
		return -1
	}
	return 0
}

func (g *Othello) String() string {
	res := ""
	for r := 0; r < Size; r++ {
		for c := 0; c < Size; c++ {
			res += fmt.Sprintf("%2d ", g.Board[r][c])
		}
		res += "\n"
	}
	return res
}
