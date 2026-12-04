import asyncio
import random
import time
import unittest
from collections import Counter
from pathlib import Path

from app import ChessEngine, GameRoom, apply_bot_move_to_room, create_room, rooms
from bataille_bot import (
    DEFAULT_MODEL_PATH,
    BatailleBot,
    create_precalibrated_model,
    get_legal_moves_bataille,
)
from bataille_formations import (
    BLACK_FORMATIONS,
    WHITE_FORMATIONS,
    apply_formation_to_board,
    get_random_formation,
)
from train_bataille_bot import FastSelfPlayAgent, simulate_headless_game


class TestBatailleFormations(unittest.TestCase):
    def _verify_side(self, formations, color):
        self.assertEqual(len(formations), 10, f"{color} must have exactly 10 formations")
        expected_material = Counter(
            "KQRRBBNNPPPPPPPP" if color == "white" else "kqrrbbnnpppppppp"
        )
        allowed_rows = range(4, 8) if color == "white" else range(0, 4)
        k_row = 7 if color == "white" else 0
        shield_row = 6 if color == "white" else 1
        k_char = "K" if color == "white" else "k"
        p_char = "P" if color == "white" else "p"
        b_char = "B" if color == "white" else "b"
        r_char = "R" if color == "white" else "r"

        seen_layouts = set()
        for formation in formations:
            name = formation["name"]
            pieces = formation["pieces"]
            self.assertEqual(len(pieces), 16, f"{name}: must contain 16 pieces")

            coords = [(r, c) for _, r, c in pieces]
            self.assertEqual(len(set(coords)), 16, f"{name}: overlapping pieces detected")
            self.assertEqual(
                Counter(p for p, _, _ in pieces),
                expected_material,
                f"{name}: invalid regulatory material",
            )

            for _, r, c in pieces:
                self.assertIn(r, allowed_rows, f"{name}: row {r} outside half-board")
                self.assertIn(c, range(8), f"{name}: col {c} out of bounds")

            layout_key = frozenset(pieces)
            self.assertNotIn(layout_key, seen_layouts, f"{name}: duplicate formation")
            seen_layouts.add(layout_key)

            board = [[""] * 8 for _ in range(8)]
            apply_formation_to_board(board, color, formation)

            kings = [(r, c) for p, r, c in pieces if p == k_char]
            self.assertEqual(len(kings), 1)
            kr, kc = kings[0]
            self.assertEqual(kr, k_row, f"{name}: King must sit on back rank {k_row}")
            shield_count = sum(
                1 for dc in (-1, 0, 1)
                if 0 <= kc + dc < 8 and board[shield_row][kc + dc] == p_char
            )
            self.assertGreaterEqual(shield_count, 2, f"{name}: King lacks pawn shield")

            bishops = [(r, c) for p, r, c in pieces if p == b_char]
            self.assertEqual(len(bishops), 2)
            self.assertNotEqual(
                (bishops[0][0] + bishops[0][1]) % 2,
                (bishops[1][0] + bishops[1][1]) % 2,
                f"{name}: Bishops must occupy opposite square colors",
            )

            for p, r, c in pieces:
                if p in (b_char, r_char):
                    moves = ChessEngine.get_piece_moves(board, r, c, color, "bataille", {})
                    self.assertGreaterEqual(len(moves), 1, f"{name}: trapped {p} at {(r, c)}")
                    if p == b_char:
                        fwd_dr = -1 if color == "white" else 1
                        fwd = [m for m in moves if (m["to"][0] - r) * fwd_dr > 0]
                        self.assertGreaterEqual(len(fwd), 1, f"{name}: bishop at {(r, c)} blocked forward")

    def test_twenty_formations_valid(self):
        self._verify_side(WHITE_FORMATIONS, "white")
        self._verify_side(BLACK_FORMATIONS, "black")


class TestBatailleBotAndSelfPlay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not DEFAULT_MODEL_PATH.exists():
            create_precalibrated_model(DEFAULT_MODEL_PATH)
        cls.bot = BatailleBot(DEFAULT_MODEL_PATH, rng=random.Random(1200))

    def test_model_size_under_5mb(self):
        self.assertTrue(DEFAULT_MODEL_PATH.exists())
        size_bytes = DEFAULT_MODEL_PATH.stat().st_size
        self.assertLess(size_bytes, 5 * 1024 * 1024)

    def test_inference_latency_under_50ms(self):
        board = [[""] * 8 for _ in range(8)]
        apply_formation_to_board(board, "white", WHITE_FORMATIONS[0])
        apply_formation_to_board(board, "black", BLACK_FORMATIONS[0])

        t0 = time.perf_counter()
        move, promo = self.bot.choose_move(board, "white", deterministic=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertIsNotNone(move)
        self.assertIn(promo, ("Q", "R", "B", "N"))
        self.assertLess(elapsed_ms, 50.0, f"Move took {elapsed_ms:.2f} ms (>= 50 ms)")

    def test_bot_captures_hanging_queen_and_finds_mate(self):
        # Hanging Black Queen on d5 (row 3, col 3) attacked by White Rook on d1 (row 7, col 3)
        board = [[""] * 8 for _ in range(8)]
        board[7][6] = "K"
        board[7][3] = "R"
        board[6][5] = "P"
        board[6][6] = "P"
        board[0][6] = "k"
        board[1][5] = "p"
        board[1][6] = "p"
        board[3][3] = "q"

        mv, _ = self.bot.choose_move(board, "white", deterministic=True)
        self.assertEqual(mv["from"], [7, 3])
        self.assertEqual(mv["to"], [3, 3])

        # Mate-in-1: White Queen on f6 + King on g6 vs Black King on h8
        mate_board = [[""] * 8 for _ in range(8)]
        mate_board[0][7] = "k"
        mate_board[2][6] = "K"
        mate_board[2][5] = "Q"
        mv_mate, _ = self.bot.choose_move(mate_board, "white", deterministic=True)
        self.assertIsNotNone(mv_mate)
        sr, sc = mv_mate["from"]
        tr, tc = mv_mate["to"]
        mate_board[tr][tc] = mate_board[sr][sc]
        mate_board[sr][sc] = ""
        from bataille_bot import is_in_check_fast
        self.assertTrue(is_in_check_fast(mate_board, "black"))
        self.assertEqual(len(get_legal_moves_bataille(mate_board, "black")), 0)

    def test_headless_selfplay_game_completes(self):
        import json
        weights = json.loads(Path(DEFAULT_MODEL_PATH).read_text(encoding="utf-8"))
        rng = random.Random(7)
        agent = FastSelfPlayAgent(weights, rng)
        winner, moves_cnt, samples = simulate_headless_game(agent, rng, max_moves=60)
        self.assertIn(winner, ("white", "black", "draw"))
        self.assertGreater(moves_cnt, 0)
        self.assertLessEqual(moves_cnt, 60)
        self.assertGreater(len(samples), 0)

    def test_solo_vs_bot_room_flow(self):
        resp = asyncio.run(create_room(variant="bataille", color="white", clock=0, lobby=True, bot=True))
        room_id = resp["room_id"]
        room = rooms[room_id]
        try:
            self.assertTrue(room.is_bot_game)
            self.assertFalse(room.in_lobby)
            self.assertEqual(room.bot_color, "black")
            self.assertTrue(room.bataille_ready["black"])
            self.assertEqual(room.bataille_bench["black"], [])
            self.assertFalse(room.bataille_ready["white"])

            # Anti-cheat: White cannot see Black's deployment before setup completes
            masked, _ = room.get_masked_board("white")
            self.assertTrue(all(masked[r][c] == "" for r in range(4) for c in range(8)))

            # Deploy White using a valid formation and mark ready
            apply_formation_to_board(room.board, "white", get_random_formation("white", random.Random(1)))
            room.bataille_bench["white"] = []
            room.bataille_ready["white"] = True
            room.update_legal_moves()
            self.assertTrue(room.setup_completed())
            self.assertGreater(len(room.legal_moves), 0)

            # Simulate turn switching to bot and executing a legal bot move
            room.turn = room.bot_color
            room.update_legal_moves()
            moved = apply_bot_move_to_room(room)
            self.assertTrue(moved)
            self.assertEqual(room.turn, "white")
            self.assertIsNotNone(room.last_move)

            # Rematch resets bot deployment cleanly
            room.start_rematch_with_choice(None, "white")
            self.assertTrue(room.bataille_ready["black"])
            self.assertFalse(room.bataille_ready["white"])
        finally:
            rooms.pop(room_id, None)


if __name__ == "__main__":
    unittest.main()
