
import chess
import numpy as np
import json
import os
import random

MODEL_FILE = "chess_model.json"

# Material values in pawn units
PIECE_VALUES = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.2,
    chess.BISHOP: 3.3,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0
}



# 1. MACHINE LEARNING MODEL


class ChessAI:

    def __init__(self):
        # Linear function approximator
        self.weights = np.array([
            0.0, 1.0, 0.15, 0.10, 0.25, 0.10
        ], dtype=float)

        self.learning_rate = 0.01
        self.discount = 0.95

    def extract_features(self, board):
        """
        Extract numerical features from a chess position.
        All features are measured from White's perspective.
        """

        material = 0
        center = 0
        pawn_progress = 0
        development = 0
        bishop_pair = 0

        center_squares = [
            chess.D4, chess.E4, chess.D5, chess.E5
        ]

        for square, piece in board.piece_map().items():

            sign = 1 if piece.color == chess.WHITE else -1

            # Material advantage
            material += sign * PIECE_VALUES[piece.piece_type]

            # Central control
            if square in center_squares:
                center += sign

            # Pawn advancement
            if piece.piece_type == chess.PAWN:
                rank = chess.square_rank(square)
                progress = rank if piece.color else 7 - rank
                pawn_progress += sign * progress / 6

            # Minor piece development
            if piece.piece_type in (
                chess.KNIGHT, chess.BISHOP
            ):
                development += sign * (
                    3.5 - abs(chess.square_file(square) - 3.5)
                    - abs(chess.square_rank(square) - 3.5)
                ) / 7

        # Bishop pair bonus
        if len(board.pieces(chess.BISHOP, chess.WHITE)) >= 2:
            bishop_pair += 1

        if len(board.pieces(chess.BISHOP, chess.BLACK)) >= 2:
            bishop_pair -= 1

        return np.array([
            1.0,
            material / 20,
            center / 4,
            pawn_progress / 8,
            development / 4,
            bishop_pair
        ])

    def predict(self, board):
        """
        Predict the value of a position.
        Positive = good for White.
        Negative = good for Black.
        """
        features = self.extract_features(board)
        return float(np.dot(self.weights, features))

    def learn(self, current_board, next_board, reward=0):
        """
        Temporal Difference Learning (TD(0)).

        Update the weights using the difference between
        the predicted value and the observed target.
        """

        current_features = self.extract_features(current_board)
        next_value = self.predict(next_board)
        current_value = self.predict(current_board)

        target = reward + self.discount * next_value

        error = target - current_value

        self.weights += (
            self.learning_rate * error * current_features
        )

    def save_model(self):
        with open(MODEL_FILE, "w") as file:
            json.dump(self.weights.tolist(), file)

    def load_model(self):
        if os.path.exists(MODEL_FILE):
            with open(MODEL_FILE, "r") as file:
                self.weights = np.array(json.load(file))

            print("Trained machine learning model loaded!")
        else:
            print("No trained model found. Using initial weights.")


=
# 2. MINIMAX WITH ALPHA-BETA PRUNING


def evaluate(board, ai):

    if board.is_checkmate():
        # The side whose turn it is has been checkmated.
        return -10000 if board.turn == chess.WHITE else 10000

    if board.is_game_over():
        return 0

    # Convert learned evaluation into centipawn-like units
    return ai.predict(board) * 100


def minimax(board, depth, alpha, beta, maximizing, ai):

    if depth == 0 or board.is_game_over():
        return evaluate(board, ai)

    if maximizing:
        best_score = -float("inf")

        for move in board.legal_moves:
            board.push(move)

            score = minimax(
                board, depth - 1,
                alpha, beta, False, ai
            )

            board.pop()

            best_score = max(best_score, score)
            alpha = max(alpha, best_score)

            if beta <= alpha:
                break

        return best_score

    else:
        best_score = float("inf")

        for move in board.legal_moves:
            board.push(move)

            score = minimax(
                board, depth - 1,
                alpha, beta, True, ai
            )

            board.pop()

            best_score = min(best_score, score)
            beta = min(beta, best_score)

            if beta <= alpha:
                break

        return best_score


def choose_best_move(board, ai, depth=2):

    best_move = None
    best_score = -float("inf") if board.turn else float("inf")

    moves = list(board.legal_moves)
    random.shuffle(moves)

    for move in moves:
        board.push(move)

        score = minimax(
            board,
            depth - 1,
            -float("inf"),
            float("inf"),
            not board.turn,
            ai
        )

        board.pop()

        if board.turn == chess.WHITE:
            if score > best_score:
                best_score = score
                best_move = move
        else:
            if score < best_score:
                best_score = score
                best_move = move

    return best_move


# ==========================================
# 3. REINFORCEMENT LEARNING TRAINING
# ==========================================

def train_ai(ai, episodes=100):

    print("\nTraining the chess AI...")
    print("Technique: Temporal-Difference Learning (TD(0))")

    for episode in range(episodes):

        board = chess.Board()
        positions = []

        # Self-play
        while not board.is_game_over() and len(positions) < 150:

            current = board.copy()

            move = choose_best_move(
                board, ai, depth=1
            )

            if move is None:
                break

            board.push(move)
            positions.append((current, board.copy()))

        # Determine final reward from White's perspective
        outcome = board.outcome(claim_draw=True)

        reward = 0

        if outcome is not None and outcome.winner is not None:
            reward = 1 if outcome.winner == chess.WHITE else -1

        # Learn from the played positions, backwards
        for current, next_position in reversed(positions):

            terminal = next_position.is_game_over(
                claim_draw=True
            )

            if terminal:
                ai.learn(current, next_position, reward)
            else:
                ai.learn(current, next_position, 0)

        if (episode + 1) % 10 == 0:
            print(f"Training game {episode + 1}/{episodes}")

    ai.save_model()
    print("\nTraining complete!")
    print("Model saved to", MODEL_FILE)



# 4. PLAY CHESS AGAINST THE AI


def play_game(ai):

    board = chess.Board()

    print("\n================================")
    print("       MACHINE LEARNING CHESS")
    print("================================")

    print("You play as White.")
    print("The AI plays as Black.")
    print("Enter moves in UCI format, e.g. e2e4")
    print("Type 'quit' to exit.\n")

    while not board.is_game_over():

        print(board)
        print("\nTurn:", "White" if board.turn else "Black")

        if board.turn == chess.WHITE:

            user_move = input("Your move: ").strip()

            if user_move.lower() == "quit":
                break

            try:
                move = chess.Move.from_uci(user_move)

                if move not in board.legal_moves:
                    print("Illegal move! Try again.\n")
                    continue

                board.push(move)

            except ValueError:
                print("Invalid move format! Try again.\n")

        else:

            print("\nAI is thinking...")

            move = choose_best_move(
                board, ai, depth=3
            )

            if move is None:
                break

            print("AI chooses:", board.san(move))

            board.push(move)

        print()

    print("\nFinal position:")
    print(board)

    print("\nGame result:", board.result(claim_draw=True))

    print("Reason:", board.outcome(claim_draw=True))



# 5. MAIN PROGRAM


def main():

    ai = ChessAI()

    ai.load_model()

    print("\n1. Train the AI")
    print("2. Play chess")
    print("3. Train and then play")

    choice = input("\nSelect option: ").strip()

    if choice == "1":

        episodes = int(
            input("Number of training games (e.g. 100): ")
        )

        train_ai(ai, episodes)

    elif choice == "2":

        play_game(ai)

    elif choice == "3":

        episodes = int(
            input("Number of training games: ")
        )

        train_ai(ai, episodes)
        play_game(ai)

    else:
        print("Invalid option!")


if __name__ == "__main__":
    main()
