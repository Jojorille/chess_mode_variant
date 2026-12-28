import asyncio
import random
import time
import unittest

from app import apply_bot_move_to_room, create_room, rooms
from dame_cachee_bot import DEFAULT_MODEL_PATH
from dame_cachee_bot_im import (
    IM_MODEL_PATH,
    AdvancedOpponentHQBeliefTracker,
    DameCacheeIMBot,
    choose_im_hidden_queen_pawn,
    create_precalibrated_im_model,
)
from train_dame_cachee_im import (
    FastIMSelfPlayAgent,
    create_initial_castling_rights,
    create_initial_hq_board,
    simulate_im_headless_game,
)


class TestDameCacheeIMBot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not IM_MODEL_PATH.exists():
            create_precalibrated_im_model(IM_MODEL_PATH)
        cls.bot = DameCacheeIMBot(IM_MODEL_PATH, rng=random.Random(2200))

    def test_model_size_under_15mb_and_amateur_intact(self):
        self.assertTrue(IM_MODEL_PATH.exists())
        self.assertLess(IM_MODEL_PATH.stat().st_size, 15 * 1024 * 1024)
        self.assertTrue(DEFAULT_MODEL_PATH.exists(), "Amateur 1200 model must remain untouched")

    def test_symmetric_host_pawn_selection(self):
        rng = random.Random(42)
        w_cols = {choose_im_hidden_queen_pawn("white", rng)[1] for _ in range(100)}
        b_cols = {choose_im_hidden_queen_pawn("black", rng)[1] for _ in range(100)}
        self.assertGreaterEqual(len(w_cols), 5)
        self.assertGreaterEqual(len(b_cols), 5)

    def test_advanced_bayesian_tracker_updates_without_cheating(self):
        tracker = AdvancedOpponentHQBeliefTracker("black")
        g0 = tracker.to_grid()
        for c in range(8):
            self.assertAlmostEqual(g0[6][c], 1.0 / 8.0, places=6)

        board = create_initial_hq_board()
        # White pushes pawn e2 -> e4 (depth = 3), then captures or advances to rank 5
        board[6][4] = ""
        board[3][4] = "P"
        tracker.on_opponent_move(6, 4, 3, 4, revealed_flag=False, is_capture=False, board_after=board, ply_count=6)
        g1 = tracker.to_grid()
        self.assertEqual(g1[6][4], 0.0)
        self.assertGreater(g1[3][4], g1[6][0], "Aggressive pawn advance should increase Bayesian probability")
        self.assertAlmostEqual(sum(sum(r) for r in g1), 1.0, places=6)
        self.assertEqual(len(tracker.recent_moves), 1)

        # Capture another pawn -> renormalizes
        tracker.on_capture_at(6, 0, was_opp_hq_revealed=False)
        g2 = tracker.to_grid()
        self.assertEqual(g2[6][0], 0.0)
        self.assertAlmostEqual(sum(sum(r) for r in g2), 1.0, places=6)

        # Official reveal clears probabilities
        tracker.on_opponent_move(3, 4, 1, 6, revealed_flag=True)
        self.assertTrue(tracker.opp_hq_revealed)
        self.assertAlmostEqual(sum(sum(r) for r in tracker.to_grid()), 0.0, places=6)

    def test_zero_cheat_isolation_in_room(self):
        """IM bot receives identical masked input and returns identical deterministic move
        regardless of which unrevealed pawn the human hides the Queen on."""
        chosen_moves = []
        for human_hq_col in (0, 3, 7):
            resp = asyncio.run(
                create_room(variant="hidden_queen", color="white", clock=0, lobby=True, bot=True, bot_level="im")
            )
            room_id = resp["room_id"]
            room = rooms[room_id]
            try:
                self.assertEqual(room.bot_level, "im")
                self.assertIsInstance(room.bot_hq_tracker, AdvancedOpponentHQBeliefTracker)
                room.hidden_queen["white"] = [6, human_hq_col]
                room.hidden_queen["black"] = [1, 4]
                room.turn = "black"
                room.update_legal_moves()

                observed, _ = room.get_masked_board("black")
                self.assertEqual(observed[6][human_hq_col], "P")
                flat = [m for lst in room.legal_moves.values() for m in lst]
                bot = DameCacheeIMBot(IM_MODEL_PATH, rng=random.Random(77))
                mv, _ = bot.choose_move(
                    observed_board=observed,
                    bot_color="black",
                    own_hidden_queen=room.hidden_queen["black"],
                    own_hq_revealed=False,
                    opp_hq_revealed=False,
                    opp_belief_grid=room.bot_hq_tracker.to_grid(),
                    en_passant_target=room.en_passant_target,
                    castling_rights=room.castling_rights,
                    legal_moves=flat,
                    deterministic=True,
                )
                self.assertIsNotNone(mv)
                chosen_moves.append((tuple(mv["from"]), tuple(mv["to"])))
            finally:
                rooms.pop(room_id, None)

        self.assertEqual(len(set(chosen_moves)), 1, f"IM bot decision leaked hidden info: {chosen_moves}")

    def test_open_middlegame_latency_under_1s(self):
        # Open middlegame position with many legal moves
        board = [
            ["r", "", "b", "q", "k", "", "", "r"],
            ["p", "p", "", "p", "p", "p", "b", "p"],
            ["", "", "n", "", "", "n", "p", ""],
            ["", "", "", "", "", "", "", ""],
            ["", "", "B", "P", "P", "", "", ""],
            ["", "", "N", "", "", "N", "", ""],
            ["P", "P", "P", "", "", "P", "P", "P"],
            ["R", "", "B", "Q", "K", "", "", "R"],
        ]
        tracker = AdvancedOpponentHQBeliefTracker("white")
        tracker.sync_with_observed_board(board, opp_hq_revealed=False)
        castling = create_initial_castling_rights()

        t0 = time.perf_counter()
        mv, promo = self.bot.choose_move(
            observed_board=board,
            bot_color="white",
            own_hidden_queen=[6, 2],
            own_hq_revealed=False,
            opp_hq_revealed=False,
            opp_belief_grid=tracker.to_grid(),
            castling_rights=castling,
            max_time_ms=850.0,
            deterministic=True,
            ply_count=16,
        )
        elapsed_s = time.perf_counter() - t0
        self.assertIsNotNone(mv)
        self.assertIn(promo, ("Q", "R", "B", "N"))
        self.assertLess(elapsed_s, 1.0, f"IM bot took {elapsed_s:.3f}s (>= 1.0s)")

    def test_room_im_and_amateur_coexist(self):
        for level in ("im", "amateur"):
            resp = asyncio.run(
                create_room(variant="hidden_queen", color="white", clock=0, lobby=False, bot=True, bot_level=level)
            )
            room_id = resp["room_id"]
            room = rooms[room_id]
            try:
                self.assertEqual(resp["bot_level"], level)
                room.hidden_queen["white"] = [6, 3]
                room.hidden_queen["black"] = [1, 4]
                room.hq_setup_locked = True
                room.turn = "black"
                room.update_legal_moves()
                moved = apply_bot_move_to_room(room)
                self.assertTrue(moved)
                self.assertEqual(room.turn, "white")
                self.assertIsNotNone(room.last_bot_think_ms)
                self.assertLess(room.last_bot_think_ms, 1000.0)
            finally:
                rooms.pop(room_id, None)

    def test_headless_selfplay_game_completes(self):
        import json
        with IM_MODEL_PATH.open("r", encoding="utf-8") as f:
            weights = json.load(f)
        rng = random.Random(1234)
        agent = FastIMSelfPlayAgent(weights, rng)
        winner, plies, samples = simulate_im_headless_game(agent, rng, max_moves=35)
        self.assertIn(winner, ("white", "black", "draw"))
        self.assertGreater(plies, 0)
        self.assertEqual(len(samples), plies)


if __name__ == "__main__":
    unittest.main()
