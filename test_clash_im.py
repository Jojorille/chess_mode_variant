import asyncio
import random
import time
import unittest

from app import (
    broadcast_state,
    create_room,
    preload_bot_models,
    rooms,
    run_clash_loop,
    websocket_endpoint,
)
from clash_bot import DEFAULT_MODEL_PATH as AMATEUR_MODEL_PATH, ClashBot, get_clash_bot
from clash_bot_im import (
    IM_CLASH_MODEL_PATH,
    ClashIMBot,
    create_precalibrated_clash_im_model,
    get_clash_im_bot,
)
from clash_chess import ACTIVATION_TIMES, COOLDOWN_TIMES, ClashChessEngine
from test_clash_chess import FakeWebSocket
from train_clash_im import NerveuxClashBot, simulate_clash_im_match


class TestClashIMBot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not IM_CLASH_MODEL_PATH.exists():
            create_precalibrated_clash_im_model(IM_CLASH_MODEL_PATH)
        cls.bot = ClashIMBot(IM_CLASH_MODEL_PATH, rng=random.Random(2200))

    def test_model_size_under_15mb_and_amateur_intact(self):
        self.assertTrue(IM_CLASH_MODEL_PATH.exists())
        self.assertLess(IM_CLASH_MODEL_PATH.stat().st_size, 15 * 1024 * 1024)
        self.assertTrue(AMATEUR_MODEL_PATH.exists(), "Amateur 1200 Clash model must remain untouched")

        preload_bot_models()
        self.assertIs(get_clash_im_bot(), get_clash_im_bot())
        self.assertIsNot(get_clash_im_bot(), get_clash_bot())

    def test_zero_cheat_isolation(self):
        """IM bot output is identical regardless of opponent energy or hidden move target."""
        actions = []
        for opp_energy, white_target_r in ((1.0, 4), (19.0, 2)):
            engine = ClashChessEngine()
            engine.start()
            engine.energy["white"] = 12.0
            engine.energy["black"] = 12.0
            wq = engine.spawn_piece("white", "q", 7, 3)
            self.assertIsNotNone(wq)
            wq.state = "ACTIVE"
            wq.state_timer = 0.0
            engine.energy["white"] = 10.0
            self.assertTrue(engine.move_piece("white", wq.id, white_target_r, 3))
            engine.energy["white"] = opp_energy
            engine.tick(0.25)

            view = engine.get_state_for_player("black")
            self.assertNotIn("energy", view)
            self.assertNotIn("opponent_energy", view)
            for p in view["pieces"]:
                if p["color"] == "white":
                    self.assertIsNone(p["target"])

            act = self.bot.choose_action(view, "black", deterministic=True)
            key = (act.get("type"), act.get("piece"), act.get("piece_id"), tuple(act.get("to") or ()), act.get("row"), act.get("col"))
            actions.append(key)

        self.assertEqual(actions[0], actions[1], f"IM bot leaked opponent secrets: {actions}")

    def test_inference_latency_under_15ms(self):
        engine = ClashChessEngine()
        engine.start()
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
        engine.tick(0.20)

        view = engine.get_state_for_player("black")
        self.bot.choose_action(view, "black", deterministic=True)
        timings = []
        for _ in range(20):
            t0 = time.perf_counter()
            act = self.bot.choose_action(view, "black", deterministic=True)
            timings.append((time.perf_counter() - t0) * 1000.0)
            self.assertIn(act["type"], ("move", "spawn", "wait", "promote"))

        max_ms = max(timings)
        avg_ms = sum(timings) / len(timings)
        print(f"[Benchmark ClashIMBot] decisions=20 avg={avg_ms:.2f}ms max={max_ms:.2f}ms")
        self.assertLess(max_ms, 15.0, f"IM bot decision took {max_ms:.2f} ms (>= 15 ms)")

    def test_beats_nerveux_and_amateur_clearly(self):
        rng = random.Random(2026)
        im_bot = ClashIMBot(IM_CLASH_MODEL_PATH, rng=rng)
        nerveux_bot = NerveuxClashBot(rng=rng)
        amateur_bot = ClashBot(AMATEUR_MODEL_PATH, rng=rng)

        for label, opp in (("Nerveux", nerveux_bot), ("Amateur1200", amateur_bot)):
            wins = losses = draws = 0
            n_games = 12
            for g in range(n_games):
                im_color = "white" if (g % 2 == 0) else "black"
                w_b, b_b = (im_bot, opp) if im_color == "white" else (opp, im_bot)
                winner, _, _, _ = simulate_clash_im_match(w_b, b_b, max_sim_sec=180.0)
                if winner == im_color:
                    wins += 1
                elif winner == "draw":
                    draws += 1
                else:
                    losses += 1
            score_pct = ((wins + 0.5 * draws) / n_games) * 100.0
            print(f"[ClashIM vs {label}] W={wins} D={draws} L={losses} score={score_pct:.1f}%")
            self.assertGreater(wins, losses, f"Expected IM bot to beat {label}: W={wins} D={draws} L={losses}")
            self.assertGreaterEqual(score_pct, 60.0, f"Expected >= 60% vs {label}, got {score_pct:.1f}%")

    def test_room_im_level_flow_and_rematch(self):
        async def run_flow():
            resp = await create_room(variant="clash_chess", color="white", clock=0, lobby=True, bot=True, bot_level="im")
            self.assertEqual(resp["bot_level"], "im")
            self.assertTrue(resp["is_bot_game"])
            rid = resp["room_id"]
            room = rooms[rid]
            try:
                ws_human = FakeWebSocket()
                room.players["white"] = ws_human
                await broadcast_state(room)
                init_msg = ws_human.sent_messages[-1]
                self.assertEqual(init_msg["bot_level"], "im")
                self.assertEqual(init_msg["bot_color"], "black")

                room.clash_engine.start()
                room.status = room.clash_engine.status
                room.next_clash_bot_action_at = 0.0
                task = asyncio.create_task(run_clash_loop(room))
                room.clash_task = task
                await asyncio.sleep(0.55)
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

                black_pieces = [p for p in room.clash_engine.pieces if p.color == "black"]
                self.assertGreater(len(black_pieces), 1)
                self.assertIsNotNone(room.last_bot_think_ms)
                self.assertLess(room.last_bot_think_ms, 15.0)

                ws_human.incoming = [{"type": "resign"}]
                await websocket_endpoint(ws_human, rid, "white")
                if room.countdown_task and not room.countdown_task.done():
                    room.countdown_task.cancel()
                    await asyncio.gather(room.countdown_task, return_exceptions=True)
                self.assertEqual(room.clash_engine.status, "game_over")
                room.start_rematch_with_choice(ws_human, "white")
                self.assertEqual(room.clash_engine.status, "waiting")
                self.assertEqual(room.bot_level, "im")
            finally:
                room.cancel_tasks()
                rooms.pop(rid, None)

        asyncio.run(run_flow())


if __name__ == "__main__":
    unittest.main()
