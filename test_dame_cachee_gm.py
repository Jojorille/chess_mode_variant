import asyncio
import json
import random
import time
import unittest
from collections import deque

from app import apply_bot_move_to_room, create_room, rooms
from dame_cachee_bot import DEFAULT_MODEL_PATH
from dame_cachee_bot_gm import (
    GM_MODEL_PATH,
    DameCacheeGMBot,
    GMOpponentHQBeliefTracker,
    create_precalibrated_gm_model,
)
from dame_cachee_bot_im import IM_MODEL_PATH
from train_dame_cachee_gm import (
    FastGMSelfPlayAgent,
    create_initial_castling_rights,
    create_initial_hq_board,
    simulate_gm_headless_game,
)


class TestDameCacheeGMBot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not GM_MODEL_PATH.exists():
            create_precalibrated_gm_model(GM_MODEL_PATH)
        cls.bot = DameCacheeGMBot(GM_MODEL_PATH)

    def test_model_size_under_25mb_and_lower_bots_intact(self):
        self.assertTrue(GM_MODEL_PATH.exists())
        self.assertLess(GM_MODEL_PATH.stat().st_size, 25 * 1024 * 1024)
        self.assertTrue(DEFAULT_MODEL_PATH.exists(), "Amateur 1200 model must remain untouched")
        self.assertTrue(IM_MODEL_PATH.exists(), "IM 2200 model must remain untouched")

    def test_anti_repetition_20_consecutive_games_both_colors(self):
        """Over 20 consecutive games keeping the same color, the chosen host pawn
        must never match the immediately preceding game's pawn and must span wings too."""
        for color, expected_row in (("white", 6), ("black", 1)):
            recent = deque(maxlen=3)
            picks = []
            for _ in range(20):
                pos = self.bot.choose_host_pawn(color, recent_cols=recent)
                self.assertEqual(pos[0], expected_row)
                self.assertIn(pos[1], range(8))
                if picks:
                    self.assertNotEqual(
                        pos[1],
                        picks[-1],
                        f"Consecutive repeat detected for {color}: {picks[-1]} -> {pos[1]}",
                    )
                picks.append(pos[1])
            unique_cols = set(picks)
            self.assertGreaterEqual(len(unique_cols), 5, f"Insufficient diversity for {color}: {picks}")
            self.assertTrue(
                bool(unique_cols & {0, 1, 6, 7}),
                f"Expected wing pawns (a/b/g/h) among picks for {color}: {picks}",
            )

    def test_rematch_in_room_never_repeats_previous_gm_pawn(self):
        resp = asyncio.run(
            create_room(variant="hidden_queen", color="white", clock=0, lobby=False, bot=True, bot_level="gm")
        )
        room_id = resp["room_id"]
        room = rooms[room_id]
        try:
            prev_col = None
            seen_cols = set()
            for _ in range(20):
                room.start_rematch_with_choice(None, "white")
                self.assertEqual(room.bot_color, "black")
                pos = self.bot.choose_host_pawn(room.bot_color, recent_cols=room.gm_hq_recent_cols)
                room.hidden_queen[room.bot_color] = pos
                if prev_col is not None:
                    self.assertNotEqual(pos[1], prev_col)
                prev_col = pos[1]
                seen_cols.add(pos[1])
            self.assertGreaterEqual(len(seen_cols), 5)
            self.assertTrue(bool(seen_cols & {0, 1, 6, 7}))
        finally:
            rooms.pop(room_id, None)

    def test_gm_bayesian_tracker_zero_cheat_and_renormalization(self):
        tracker = GMOpponentHQBeliefTracker("black")
        g0 = tracker.to_grid()
        for c in range(8):
            self.assertAlmostEqual(g0[6][c], 1.0 / 8.0, places=6)

        board = create_initial_hq_board()
        # Move White pawn e2 -> e4 (aligning on e-file toward Black King at e8)
        board[6][4] = ""
        board[3][4] = "P"
        tracker.on_opponent_move(
            6, 4, 3, 4, revealed_flag=False, is_capture=False, board_after=board, ply_count=6
        )
        g1 = tracker.to_grid()
        self.assertEqual(g1[6][4], 0.0)
        self.assertGreater(g1[3][4], g1[6][0])
        self.assertAlmostEqual(sum(sum(r) for r in g1), 1.0, places=6)

        tracker.on_capture_at(6, 0, was_opp_hq_revealed=False)
        g2 = tracker.to_grid()
        self.assertEqual(g2[6][0], 0.0)
        self.assertAlmostEqual(sum(sum(r) for r in g2), 1.0, places=6)

        tracker.on_opponent_move(3, 4, 1, 6, revealed_flag=True)
        self.assertTrue(tracker.opp_hq_revealed)
        self.assertAlmostEqual(sum(sum(r) for r in tracker.to_grid()), 0.0, places=6)

    def test_zero_cheat_isolation_in_room(self):
        """GM bot returns identical deterministic move regardless of which unrevealed
        pawn holds the human's Hidden Queen."""
        chosen = []
        for human_hq_col in (0, 3, 7):
            resp = asyncio.run(
                create_room(variant="hidden_queen", color="white", clock=0, lobby=True, bot=True, bot_level="gm")
            )
            room_id = resp["room_id"]
            room = rooms[room_id]
            try:
                self.assertEqual(room.bot_level, "gm")
                self.assertIsInstance(room.bot_hq_tracker, GMOpponentHQBeliefTracker)
                room.hidden_queen["white"] = [6, human_hq_col]
                room.hidden_queen["black"] = [1, 4]
                room.turn = "black"
                room.update_legal_moves()

                observed, _ = room.get_masked_board("black")
                self.assertEqual(observed[6][human_hq_col], "P")
                flat = [m for lst in room.legal_moves.values() for m in lst]
                bot = DameCacheeGMBot(GM_MODEL_PATH, rng=random.Random(101))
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
                chosen.append((tuple(mv["from"]), tuple(mv["to"])))
            finally:
                rooms.pop(room_id, None)

        self.assertEqual(len(set(chosen)), 1, f"GM bot leaked hidden info: {chosen}")

    def test_open_middlegame_latency_under_1s(self):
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
        tracker = GMOpponentHQBeliefTracker("white")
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
        self.assertLess(elapsed_s, 1.0, f"GM bot took {elapsed_s:.3f}s (>= 1.0s)")

    def test_all_three_levels_coexist_in_rooms(self):
        for level in ("amateur", "im", "gm"):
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
                self.assertTrue(apply_bot_move_to_room(room))
                self.assertEqual(room.turn, "white")
                self.assertIsNotNone(room.last_bot_think_ms)
                self.assertLess(room.last_bot_think_ms, 1000.0)
            finally:
                rooms.pop(room_id, None)

    def test_headless_gm_selfplay_completes(self):
        with GM_MODEL_PATH.open("r", encoding="utf-8") as f:
            weights = json.load(f)
        rng = random.Random(2600)
        agent = FastGMSelfPlayAgent(weights, rng)
        winner, plies, samples = simulate_gm_headless_game(agent, rng, max_moves=35)
        self.assertIn(winner, ("white", "black", "draw"))
        self.assertGreater(plies, 0)
        self.assertEqual(len(samples), plies)


if __name__ == "__main__":
    unittest.main()
