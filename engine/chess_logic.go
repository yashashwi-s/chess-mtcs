package engine

import (
	"github.com/notnil/chess"
)

// goTypeToPython maps notnil/chess PieceType to python-chess piece_type.
//
//   notnil/chess:  King=1, Queen=2, Rook=3, Bishop=4, Knight=5, Pawn=6
//   python-chess:  Pawn=1, Knight=2, Bishop=3, Rook=4,  Queen=5, King=6
//
// Conversion: pythonType = 7 - goType
var goTypeToPython = [7]int{0, 6, 5, 4, 3, 2, 1}

type ChessWrapper struct {
	Game *chess.Game
}

func NewChessWrapper() *ChessWrapper {
	return &ChessWrapper{Game: chess.NewGame()}
}

func (c *ChessWrapper) GetStateTensor() []float32 {
	tensor := make([]float32, 18*8*8)
	board := c.Game.Position().Board()

	// Pieces mapping — convert to python-chess plane order
	for sq := 0; sq < 64; sq++ {
		p := board.Piece(chess.Square(sq))
		if p == chess.NoPiece {
			continue
		}

		pythonType := goTypeToPython[int(p.Type())] // 1..6 in python-chess convention
		plane := pythonType - 1                      // 0..5
		if p.Color() == chess.Black {
			plane += 6
		}

		r, col := sq/8, sq%8
		tensor[plane*64+r*8+col] = 1.0
	}

	// Turn
	if c.Game.Position().Turn() == chess.White {
		for i := 0; i < 64; i++ {
			tensor[12*64+i] = 1.0
		}
	}

	// Castling simplified
	rights := c.Game.Position().CastleRights()
	if rights.CanCastle(chess.White, chess.QueenSide) { tensor[13*64+0] = 1.0 }
	if rights.CanCastle(chess.White, chess.KingSide)  { tensor[13*64+7] = 1.0 }
	if rights.CanCastle(chess.Black, chess.QueenSide) { tensor[14*64+56] = 1.0 }
	if rights.CanCastle(chess.Black, chess.KingSide)  { tensor[14*64+63] = 1.0 }

	return tensor
}

// BoardToDisplay converts the current position to an 8x8 int array
// using python-chess piece type convention (Pawn=1..King=6, negative=black)
// with rank 8 at row 0 (top) for correct display orientation.
func (c *ChessWrapper) BoardToDisplay() [8][8]int {
	var board [8][8]int
	b := c.Game.Position().Board()
	for sq := 0; sq < 64; sq++ {
		p := b.Piece(chess.Square(sq))
		if p == chess.NoPiece {
			continue
		}
		val := goTypeToPython[int(p.Type())] // python-chess convention
		if p.Color() == chess.Black {
			val = -val
		}
		// Flip vertically: sq/8=0 is rank 1 (bottom), display row 7
		board[7-sq/8][sq%8] = val
	}
	return board
}

func (c *ChessWrapper) EncodeMove(m *chess.Move) int {
	return int(m.S1())*64 + int(m.S2())
}

func (c *ChessWrapper) GetValidMoves() []*chess.Move {
	return c.Game.ValidMoves()
}

func (c *ChessWrapper) ApplyMove(m *chess.Move) {
	c.Game.Move(m)
}

func (c *ChessWrapper) IsTerminal() bool {
	return c.Game.Outcome() != chess.NoOutcome
}

func (c *ChessWrapper) GetWinner() float64 {
	outcome := c.Game.Outcome()
	if outcome == chess.WhiteWon {
		return 1.0
	} else if outcome == chess.BlackWon {
		return -1.0
	}
	return 0.0
}
