import asyncio
import json
import random
import tempfile
import time
import unittest
from pathlib import Path

from app import (
    GameRoom,
    broadcast_state,
    create_room,
    preload_bot_models,
    rooms,
    run_clash_loop,
    step_clash_bot_in_room,
    websocket_endpoint,
)
from clash_bot import (
    DEFAULT_MODEL_PATH,
    ClashBot,
    create_precalibrated_model,
    get_clash_bot,
)
from clash_chess import ACTIVATION_TIMES, COOLDOWN_TIMES, ClashChessEngine
from test_clash_chess import FakeWebSocket
from train_clash_bot import SelfPlayClashAgent, simulate_headless_clash_game


class TestClashBotAndSelfPlay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not DEFAULT_MODEL_PATH.exists():
            create_precalibrated_model(DEFAULT_MODEL_PATH)
        cls.bot = ClashBot(DEFAULT_MODEL_PATH, rng=random.Random(1200))

    def test_model_size_under_5mb_and_singleton_preload(self):
        self.assertTrue(DEFAULT_MODEL_PATH.exists())
        size_bytes = DEFAULT_MODEL_PATH.stat().st_size
        self.assertLess(size_bytes, 5 * 1024 * 1024)

        preload_bot_models()
        b1 = get_clash_bot()
        b2 = get_clash_bot()
        self.assertIs(b1, b2)

    def test_inference_latency_under_10ms_and_zero_cheat(self):
        engine = ClashChessEngine()
        engine.start()
        engine.energy["white"] = 18.0
        engine.energy["black"] = 16.0

        # Populate realistic busy mid-game board (moving + cooldown + activating + active)
        for p_type, r, c in (("p", 4, 2), ("p", 4, 5), ("n", 6, 2), ("b", 6, 5), ("r", 7, 0), ("q", 7, 3)):
            engine.energy["white"] = 20.0
            engine.spawn_piece("white", p_type, r, c)
        for p_type, r, c in (("p", 3, 3), ("n", 1, 6), ("b", 1, 2), ("r", 0, 7), ("q", 0, 3)):
            engine.energy["black"] = 20.0
            engine.spawn_piece("black", p_type, r, c)
        engine.tick(2.1)

        wq = next(p for p in engine.pieces if p.color == "white" and p.piece_type == "q")
        br = next(p for p in engine.pieces if p.color == "black" and p.piece_type == "r")
        engine.energy["white"] = 15.0
        engine.energy["black"] = 15.0
        engine.move_piece("white", wq.id, 3, 3)
        engine.move_piece("black", br.id, 5, 7)
        engine.tick(0.25)

        bot_view = engine.get_state_for_player("black")
        # Confirm sanitized payload hides white energy & white move targets
        self.assertNotIn("energy", bot_view)
        self.assertNotIn("opponent_energy", bot_view)
        for p in bot_view["pieces"]:
            if p["color"] == "white":
                self.assertIsNone(p["target"])

        # Warm call then measure 20 consecutive decisions
        self.bot.choose_action(bot_view, "black", deterministic=True)
        timings = []
        for _ in range(20):
            t0 = time.perf_counter()
            act = self.bot.choose_action(bot_view, "black", deterministic=True)
            timings.append((time.perf_counter() - t0) * 1000.0)
            self.assertIn(act["type"], ("move", "spawn", "wait", "promote"))

        max_ms = max(timings)
        avg_ms = sum(timings) / len(timings)
        print(f"[Benchmark ClashBot] decisions=20 avg={avg_ms:.2f}ms max={max_ms:.2f}ms")
        self.assertLess(max_ms, 10.0, f"Inference took {max_ms:.2f} ms (>= 10 ms limit)")

    def test_royal_dodge_and_stationary_punish(self):
        # 1. Black King at (0, 4) under direct horizontal attack from moving White Queen at (0, 0)->(0, 4)
        e_dodge = ClashChessEngine()
        e_dodge.start()
        e_dodge.energy["white"] = 12.0
        e_dodge.energy["black"] = 4.0
        wq = e_dodge.spawn_piece("white", "q", 5, 0)
        wq.row, wq.col, wq.x, wq.y = 0, 0, 0.0, 0.0
        wq.state = "ACTIVE"
        wq.state_timer = 0.0
        self.assertTrue(e_dodge.move_piece("white", wq.id, 0, 4))
        e_dodge.tick(0.1)

        view_dodge = e_dodge.get_state_for_player("black")
        act_dodge = self.bot.choose_action(view_dodge, "black", deterministic=True)
        self.assertEqual(act_dodge["type"], "move")
        self.assertTrue(act_dodge["piece_id"].startswith("b_k_"))
        # Must step off rank 0 to dodge the Queen sweeping horizontally along rank 0!
        self.assertGreater(act_dodge["to"][0], 0)

        # 2. Moving attacker always beats immobile Queen: White Pawn at (4, 3) takes Black Queen in COOLDOWN at (3, 4)
        e_punish = ClashChessEngine()
        e_punish.start()
        e_punish.energy["white"] = 5.0
        e_punish.energy["black"] = 10.0
        wp = e_punish.spawn_piece("white", "p", 4, 3)
        bq = e_punish.spawn_piece("black", "q", 3, 4)
        e_punish.tick(ACTIVATION_TIMES["q"])
        bq.state = "COOLDOWN"
        bq.state_timer = COOLDOWN_TIMES["q"]
        bq.state_duration = COOLDOWN_TIMES["q"]

        view_punish = e_punish.get_state_for_player("white")
        act_punish = self.bot.choose_action(view_punish, "white", deterministic=True)
        self.assertEqual(act_punish["type"], "move")
        self.assertEqual(act_punish["piece_id"], wp.id)
        self.assertEqual(act_punish["to"], [3, 4])

    def test_instant_promotion_and_accelerated_self_play(self):
        # Pending promotion should trigger immediate Queen promotion
        e_promo = ClashChessEngine()
        e_promo.start()
        wp = e_promo.spawn_piece("white", "p", 4, 1)
        e_promo.tick(ACTIVATION_TIMES["p"])
        wp.row, wp.col, wp.x, wp.y = 0, 1, 1.0, 0.0
        wp.state = "PROMOTING"
        act = self.bot.choose_action(e_promo.get_state_for_player("white"), "white", deterministic=True)
        self.assertEqual(act["type"], "promote")
        self.assertEqual(act["piece"], "q")

        # Accelerated self-play completes without time.sleep and produces valid PPO samples
        weights = json.loads(Path(DEFAULT_MODEL_PATH).read_text(encoding="utf-8"))
        rng = random.Random(99)
        agent = SelfPlayClashAgent(weights, rng)
        t0 = time.monotonic()
        winner, sim_sec, samples = simulate_headless_clash_game(agent, rng)
        real_sec = time.monotonic() - t0
        self.assertIn(winner, ("white", "black", "draw"))
        self.assertGreater(sim_sec, 1.0)
        self.assertGreater(len(samples), 0)
        self.assertLess(real_sec, 5.0, "Simulated self-play game must run quickly without real-time sleep")

    def test_solo_vs_bot_clash_room_flow_and_rematch(self):
        async def run_flow():
            resp = await create_room(variant="clash_chess", color="white", clock=0, lobby=True, bot=True)
            self.assertTrue(resp["is_bot_game"])
            self.assertFalse(resp["is_client_bot_game"])
            self.assertFalse(resp["in_lobby"])
            self.assertEqual(resp["host_color"], "white")
            self.assertEqual(resp["guest_color"], "black")

            rid = resp["room_id"]
            room = rooms[rid]
            try:
                ws_human = FakeWebSocket()
                room.players["white"] = ws_human
                await broadcast_state(room)
                init_msg = ws_human.sent_messages[-1]
                self.assertTrue(init_msg["is_bot_game"])
                self.assertEqual(init_msg["bot_level"], "amateur")
                self.assertEqual(init_msg["bot_color"], "black")
                self.assertEqual(init_msg["players_count"], 2)

                room.clash_engine.start()
                room.status = room.clash_engine.status
                room.next_clash_bot_action_at = 0.0
                task = asyncio.create_task(run_clash_loop(room))
                room.clash_task = task

                await asyncio.sleep(0.75)
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

                # Bot must have taken at least one real action (spawn/move) cleanly inside the tick loop
                black_pieces = [p for p in room.clash_engine.pieces if p.color == "black"]
                self.assertGreater(len(black_pieces), 1, "Clash bot should summon pieces during match")
                self.assertIsNotNone(room.last_bot_think_ms)
                self.assertLess(room.last_bot_think_ms, 15.0)

                # End game via resign as White & verify rematch resets countdown and engine state
                ws_human.incoming = [{"type": "resign"}]
                await websocket_endpoint(ws_human, rid, "white")
                if room.countdown_task and not room.countdown_task.done():
                    room.countdown_task.cancel()
                    await asyncio.gather(room.countdown_task, return_exceptions=True)
                self.assertEqual(room.clash_engine.status, "game_over")
                self.assertEqual(room.clash_engine.winner, "black")

                room.start_rematch_with_choice(ws_human, "white")
                self.assertEqual(room.clash_engine.status, "waiting")
                self.assertEqual(room.clash_engine.tick_count, 0)
                self.assertEqual(len(room.clash_engine.pieces), 2)
                self.assertEqual(room.bot_color, "black")
            finally:
                room.cancel_tasks()
                rooms.pop(rid, None)

        asyncio.run(run_flow())


if __name__ == "__main__":
    unittest.main()
