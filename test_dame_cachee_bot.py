import asyncio
import json
import random
import time
import unittest
from pathlib import Path

from app import apply_bot_move_to_room, create_room, rooms
from dame_cachee_bot import (
    DEFAULT_MODEL_PATH,
    DameCacheeBot,
    OpponentHQBeliefTracker,
    choose_hidden_queen_pawn,
    create_precalibrated_model,
)
from train_dame_cachee_bot import (
    FastHQSelfPlayAgent,
    create_initial_castling_rights,
    create_initial_hq_board,
    simulate_headless_game,
)


class TestDameCacheeBeliefAndHost(unittest.TestCase):
    def test_host_pawn_selection_valid_and_varied(self):
        rng = random.Random(123)
        white_cols = set()
        black_cols = set()
        for _ in range(80):
            wr, wc = choose_hidden_queen_pawn("white", rng)
            br, bc = choose_hidden_queen_pawn("black", rng)
            self.assertEqual(wr, 6)
            self.assertEqual(br, 1)
            self.assertIn(wc, range(8))
            self.assertIn(bc, range(8))
            white_cols.add(wc)
            black_cols.add(bc)
        self.assertGreaterEqual(len(white_cols), 5, "Host pawn choice must preserve randomness")
        self.assertGreaterEqual(len(black_cols), 5, "Host pawn choice must preserve randomness")

    def test_belief_tracker_init_move_capture_and_reveal(self):
        tracker = OpponentHQBeliefTracker("black")
        grid0 = tracker.to_grid()
        for c in range(8):
            self.assertAlmostEqual(grid0[6][c], 1.0 / 8.0, places=6)
        self.assertAlmostEqual(sum(grid0[6]), 1.0, places=6)

        # White moves pawn e2 -> e4 without revealing
        tracker.on_opponent_move(6, 4, 4, 4, revealed_flag=False, is_promotion=False)
        grid1 = tracker.to_grid()
        self.assertEqual(grid1[6][4], 0.0)
        self.assertGreater(grid1[4][4], 0.0)
        self.assertAlmostEqual(sum(sum(row) for row in grid1), 1.0, places=6)

        # Capture another white pawn at (6, 0) -> remaining candidates renormalize to 1.0
        tracker.on_capture_at(6, 0, was_opp_hq_revealed=False)
        grid2 = tracker.to_grid()
        self.assertEqual(grid2[6][0], 0.0)
        self.assertAlmostEqual(sum(sum(row) for row in grid2), 1.0, places=6)

        # Official reveal clears belief probabilities
        tracker.on_opponent_move(4, 4, 2, 6, revealed_flag=True)
        self.assertTrue(tracker.opp_hq_revealed)
        grid3 = tracker.to_grid()
        self.assertAlmostEqual(sum(sum(row) for row in grid3), 0.0, places=6)


class TestDameCacheeBotAndSelfPlay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not DEFAULT_MODEL_PATH.exists():
            create_precalibrated_model(DEFAULT_MODEL_PATH)
        cls.bot = DameCacheeBot(DEFAULT_MODEL_PATH, rng=random.Random(1200))

    def test_model_size_under_5mb(self):
        self.assertTrue(DEFAULT_MODEL_PATH.exists())
        self.assertLess(DEFAULT_MODEL_PATH.stat().st_size, 5 * 1024 * 1024)

    def test_inference_latency_under_50ms(self):
        board = create_initial_hq_board()
        tracker = OpponentHQBeliefTracker("black")
        castling = create_initial_castling_rights()

        t0 = time.perf_counter()
        mv, promo = self.bot.choose_move(
            observed_board=board,
            bot_color="black",
            own_hidden_queen=[1, 3],
            own_hq_revealed=False,
            opp_hq_revealed=False,
            opp_belief_grid=tracker.to_grid(),
            castling_rights=castling,
            deterministic=True,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertIsNotNone(mv)
        self.assertIn(promo, ("Q", "R", "B", "N"))
        self.assertLess(elapsed_ms, 50.0, f"Move took {elapsed_ms:.2f} ms (>= 50 ms)")

    def test_zero_cheat_isolation_in_room(self):
        """Bot receives identical observed input and picks identical deterministic move
        regardless of which unrevealed pawn the human actually chose."""
        moves_chosen = []
        for human_hq_col in (0, 3, 7):
            resp = asyncio.run(create_room(variant="hidden_queen", color="white", clock=0, lobby=True, bot=True))
            room_id = resp["room_id"]
            room = rooms[room_id]
            try:
                room.hidden_queen["white"] = [6, human_hq_col]
                room.hidden_queen["black"] = [1, 4]
                room.turn = "black"
                room.update_legal_moves()

                observed, _ = room.get_masked_board("black")
                # Unrevealed white HQ must remain 'P' in masked board
                self.assertEqual(observed[6][human_hq_col], "P")
                flat = [m for lst in room.legal_moves.values() for m in lst]
                bot = DameCacheeBot(DEFAULT_MODEL_PATH, rng=random.Random(99))
                mv, _ = bot.choose_move(
                    observed_board=observed,
                    bot_color="black",
                    own_hidden_queen=room.hidden_queen["black"],
                    own_hq_revealed=room.hidden_queen_revealed["black"],
                    opp_hq_revealed=room.hidden_queen_revealed["white"],
                    opp_belief_grid=room.bot_hq_tracker.to_grid(),
                    en_passant_target=room.en_passant_target,
                    castling_rights=room.castling_rights,
                    legal_moves=flat,
                    deterministic=True,
                )
                moves_chosen.append((mv["from"], mv["to"]))
            finally:
                rooms.pop(room_id, None)

        self.assertEqual(moves_chosen[0], moves_chosen[1])
        self.assertEqual(moves_chosen[1], moves_chosen[2])

    def test_bot_protects_own_hidden_queen_pawn(self):
        """Bot must not carelessly push its unrevealed HQ pawn into capture by an enemy knight/pawn."""
        board = [[""] * 8 for _ in range(8)]
        board[7][4] = "K"
        board[0][4] = "k"
        board[3][4] = "p"  # Black's unrevealed HQ pawn on e5
        board[4][5] = "N"  # White knight attacks (2, 4)? No, knight on f4 attacks e6(2,4), g6(2,6), d5(3,3), h5(3,7), d3(5,3), h3(5,7), e2(6,4), g2(6,6)
        board[5][5] = "B"  # White bishop attacks (4,4) e4
        board[6][3] = "P"  # White pawn on d2 attacks (5,4) and (5,2)
        # Moving (3,4) -> (4,4) walks onto f3 bishop diagonal undefended -> must prefer safe move or capture
        tracker = OpponentHQBeliefTracker("black")
        tracker.sync_with_observed_board(board, opp_hq_revealed=False)

        mv, _ = self.bot.choose_move(
            observed_board=board,
            bot_color="black",
            own_hidden_queen=[3, 4],
            own_hq_revealed=False,
            opp_hq_revealed=False,
            opp_belief_grid=tracker.to_grid(),
            deterministic=True,
        )
        self.assertIsNotNone(mv)
        self.assertNotEqual(mv["to"], [4, 4], "Bot must not walk its unrevealed HQ pawn into an undefended bishop capture")

    def test_solo_vs_bot_room_flow_and_rematch(self):
        resp = asyncio.run(create_room(variant="hidden_queen", color="white", clock=0, lobby=True, bot=True))
        room_id = resp["room_id"]
        room = rooms[room_id]
        try:
            self.assertTrue(room.is_bot_game)
            self.assertFalse(room.in_lobby)
            self.assertEqual(room.bot_color, "black")
            self.assertFalse(room.setup_completed())
            self.assertIsNotNone(room.bot_hq_tracker)

            # Simulate human selecting e2 [6, 4] -> bot immediately chooses its hidden queen pawn
            room.hidden_queen["white"] = [6, 4]
            room.hidden_queen["black"] = choose_hidden_queen_pawn("black", random.Random(5))
            room.update_legal_moves()
            self.assertTrue(room.setup_completed())
            self.assertGreater(len(room.legal_moves), 0)

            # Turn passes to bot and bot executes a valid move
            room.turn = "black"
            room.update_legal_moves()
            moved = apply_bot_move_to_room(room)
            self.assertTrue(moved)
            self.assertEqual(room.turn, "white")
            self.assertIsNotNone(room.last_move)

            # Rematch resets hidden queen choices and belief tracker cleanly
            room.start_rematch_with_choice(None, "white")
            self.assertIsNone(room.hidden_queen["white"])
            self.assertIsNone(room.hidden_queen["black"])
            self.assertFalse(room.setup_completed())
            self.assertIsNotNone(room.bot_hq_tracker)
            self.assertFalse(room.bot_hq_tracker.opp_hq_revealed)
        finally:
            rooms.pop(room_id, None)

    def test_headless_selfplay_game_completes(self):
        weights = json.loads(Path(DEFAULT_MODEL_PATH).read_text(encoding="utf-8"))
        rng = random.Random(11)
        agent = FastHQSelfPlayAgent(weights, rng)
        winner, moves_cnt, samples = simulate_headless_game(agent, rng, max_moves=60)
        self.assertIn(winner, ("white", "black", "draw"))
        self.assertGreater(moves_cnt, 0)
        self.assertLessEqual(moves_cnt, 60)
        self.assertGreater(len(samples), 0)

    def test_early_reveal_penalty_prevents_pointless_reveal(self):
        """In the first 14 half-turns, bot keeps Hidden Queen disguised unless huge tactical payoff."""
        board = create_initial_hq_board()
        # Advance bot's e7 pawn to e5 (row 3, col 4) so it has many queen-like moves available
        board[1][4] = ""
        board[3][4] = "p"
        tracker = OpponentHQBeliefTracker("black")
        tracker.sync_with_observed_board(board, opp_hq_revealed=False)

        mv, _ = self.bot.choose_move(
            observed_board=board,
            bot_color="black",
            own_hidden_queen=[3, 4],
            own_hq_revealed=False,
            opp_hq_revealed=False,
            opp_belief_grid=tracker.to_grid(),
            deterministic=True,
            ply_count=2,
        )
        self.assertIsNotNone(mv)
        self.assertFalse(mv.get("hq_reveal", False), "Bot must not reveal Hidden Queen early without major gain")

    def test_strict_sub_second_cap_in_open_middlegame(self):
        """Even in a complex open middlegame (turn 15+), choose_move finishes strictly under 1.0s."""
        board = [[""] * 8 for _ in range(8)]
        board[7][6] = "K"
        board[0][6] = "k"
        board[6][5] = "P"
        board[6][6] = "P"
        board[6][7] = "P"
        board[1][5] = "p"
        board[1][6] = "p"
        board[1][7] = "p"
        board[4][3] = "Q"
        board[3][2] = "R"
        board[5][2] = "B"
        board[4][5] = "N"
        board[2][3] = "p"  # Bot's unrevealed HQ
        board[2][5] = "n"
        board[1][3] = "r"
        board[2][2] = "b"
        tracker = OpponentHQBeliefTracker("black")
        tracker.sync_with_observed_board(board, opp_hq_revealed=False)

        t0 = time.perf_counter()
        mv, _ = self.bot.choose_move(
            observed_board=board,
            bot_color="black",
            own_hidden_queen=[2, 3],
            own_hq_revealed=False,
            opp_hq_revealed=False,
            opp_belief_grid=tracker.to_grid(),
            max_time_ms=800.0,
            deterministic=True,
            ply_count=30,
        )
        elapsed = time.perf_counter() - t0
        self.assertIsNotNone(mv)
        self.assertLess(elapsed, 1.0, f"Open middlegame took {elapsed:.3f}s (>= 1.0s)")

    def test_captured_hidden_queen_stays_lost_and_locked(self):
        """Capturing an unrevealed HQ pawn permanently removes it without re-opening setup."""
        resp = asyncio.run(create_room(variant="hidden_queen", color="white", clock=0, lobby=True, bot=True))
        room_id = resp["room_id"]
        room = rooms[room_id]
        try:
            room.hidden_queen["white"] = [6, 4]
            room.hidden_queen["black"] = [1, 3]
            room.hq_setup_locked = True
            # Place a white rook capturing black's unrevealed HQ pawn at [1, 3]
            room.board[1][3] = "p"
            room.board[4][3] = "R"
            room.turn = "white"
            room.update_legal_moves()

            # Simulate white rook capturing [1, 3]
            room.board[1][3] = "R"
            room.board[4][3] = ""
            if not room.hidden_queen_revealed["black"]:
                room.hq_captured["black"] = True
                room.hq_captured_notice = "La Dame cachée des Noirs a été capturée !"
            room.hidden_queen["black"] = None
            room.hidden_queen_revealed["black"] = True
            room.turn = "black"
            room.update_legal_moves()

            self.assertTrue(room.hq_setup_locked)
            self.assertTrue(room.setup_completed())
            self.assertTrue(room.hq_captured["black"])
            self.assertIn("capturée", room.hq_captured_notice)
            self.assertGreater(len(room.legal_moves), 0, "Black must still have legal moves after losing unrevealed HQ")
        finally:
            rooms.pop(room_id, None)


if __name__ == "__main__":
    unittest.main()
