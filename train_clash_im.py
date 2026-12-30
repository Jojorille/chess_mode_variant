"""Headless Self-Play PPO training script for Clash Chess International Master (~2200–2400 Elo).

Ready for Kaggle Notebooks, Google Colab, and local CPU testing (auto-detects CUDA / CPU).
- Directly imports all physics, economy, speeds, cooldowns, and collision rules from
  `clash_chess.ClashChessEngine` (zero duplicated constants).
- Strict zero-cheat training: every agent reads only `engine.get_state_for_player(color)`.
- Curriculum training: mixes heuristic archetypes (Nerveux, Equilibre, Stratege) and
  Amateur ClashBot (~1200) with pure IM vs IM self-play.
- Compact Actor-Critic PyTorch network (1170 -> 192 -> 128 -> 64 -> Value(1) + Policy(12))
  exported strictly < 15 MB to models/clash_bot_2200.json (and .pt under PyTorch).
- Automatically copies final artifacts to /kaggle/working/ when running on Kaggle.
"""

import argparse
import json
import math
import random
import shutil
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from clash_bot import DEFAULT_MODEL_PATH as AMATEUR_CLASH_MODEL_PATH, ClashBot
from clash_bot_im import (
    IM_ACT_DODGE_KING,
    IM_ACT_KING_STRIKE,
    IM_ACT_PUNISH_ACTIVATING,
    IM_ACT_PUNISH_COOLDOWN,
    IM_ACT_SPAWN_BUILDUP,
    IM_ACT_WAIT_BANK,
    IM_CLASH_MODEL_PATH,
    IM_CLASH_PT_PATH,
    IM_H1,
    IM_H2,
    IM_H3,
    IM_INPUT_DIM,
    IM_NUM_ACTION_CATS,
    _build_precalibrated_clash_im_weights,
    _clamp,
    _is_square_empty_for_spawn,
    _square_in_spawn_half,
    analyze_im_kinematics,
    create_precalibrated_clash_im_model,
    encode_im_clash_sparse,
    generate_im_actions,
)
from clash_chess import (
    MATCH_DURATION,
    MATERIAL_SCORE,
    MAX_ENERGY,
    MOVE_COSTS,
    SPAWN_COSTS,
    TICK_INTERVAL,
    ClashChessEngine,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

BASE_DIR = Path(__file__).resolve().parent
CKPT_DIR = BASE_DIR / "models" / "checkpoints"
MAX_EXPORT_BYTES = 15 * 1024 * 1024


class _HeuristicBaseBot:
    """Zero-cheat heuristic opponent used for curriculum training and benchmarking."""

    def __init__(self, rng: random.Random, delay_range: Tuple[float, float]):
        self.rng = rng
        self.delay_range = delay_range

    def next_decision_delay(self, has_pending_promo: bool = False) -> float:
        if has_pending_promo:
            return self.rng.uniform(0.20, 0.30)
        return self.rng.uniform(*self.delay_range)

    def choose_action(self, player_state: dict, bot_color: str, deterministic: bool = False) -> dict:
        raise NotImplementedError


class NerveuxClashBot(_HeuristicBaseBot):
    """High-APM aggressive spammer: burns elixir quickly on pawns/moves, neglects reserves."""

    def __init__(self, rng: Optional[random.Random] = None):
        super().__init__(rng or random.Random(), (0.28, 0.42))

    def choose_action(self, player_state: dict, bot_color: str, deterministic: bool = False) -> dict:
        promos = player_state.get("pending_promotions") or []
        if promos:
            return {"type": "promote", "piece_id": promos[0]["piece_id"], "piece": "q"}

        pieces = player_state.get("pieces", [])
        energy = float(player_state.get("my_energy", 0.0))
        kin = analyze_im_kinematics(player_state, bot_color)
        pool = generate_im_actions(player_state, bot_color, kin)

        # Prefer cheap aggressive spawns and immediate forward moves; rarely waits
        scored: List[Tuple[float, dict]] = []
        for a in pool:
            if a["type"] == "wait":
                sc = -2.5
            elif a["type"] == "spawn":
                p = a["piece"]
                sc = 3.2 if p == "p" else (2.4 if p in ("n", "b") else 1.2)
            else:
                sc = a["heuristic"] * 0.55
            scored.append((sc, a))

        # Occasionally spam a pawn anywhere forward if energy >= 1
        if energy >= 1.0 and self.rng.random() < 0.35:
            my_cnt = sum(1 for p in pieces if p["color"] == bot_color)
            if my_cnt < 10:
                row_range = range(4, 6) if bot_color == "white" else range(2, 4)
                for r in row_range:
                    for c in range(8):
                        if _square_in_spawn_half(r, bot_color) and _is_square_empty_for_spawn(pieces, bot_color, r, c):
                            scored.append((3.5, {"type": "spawn", "piece": "p", "row": r, "col": c}))
                            break

        scored.sort(key=lambda item: item[0], reverse=True)
        if deterministic or len(scored) == 1:
            return scored[0][1]
        return self.rng.choice([a for _, a in scored[:3]])


class EquilibreClashBot(_HeuristicBaseBot):
    """Balanced mid-APM opponent combining moderate attacks and simple defense."""

    def __init__(self, rng: Optional[random.Random] = None):
        super().__init__(rng or random.Random(), (0.38, 0.55))

    def choose_action(self, player_state: dict, bot_color: str, deterministic: bool = False) -> dict:
        promos = player_state.get("pending_promotions") or []
        if promos:
            return {"type": "promote", "piece_id": promos[0]["piece_id"], "piece": "q"}

        kin = analyze_im_kinematics(player_state, bot_color)
        pool = generate_im_actions(player_state, bot_color, kin)
        scored = [(a["heuristic"] * 0.85, a) for a in pool]
        scored.sort(key=lambda item: item[0], reverse=True)
        if deterministic or len(scored) == 1:
            return scored[0][1]
        return self.rng.choice([a for _, a in scored[:3]])


class StrategeClashBot(_HeuristicBaseBot):
    """Patient opponent: banks elixir for Queen/Rook and punishes cooldown windows."""

    def __init__(self, rng: Optional[random.Random] = None):
        super().__init__(rng or random.Random(), (0.42, 0.60))

    def choose_action(self, player_state: dict, bot_color: str, deterministic: bool = False) -> dict:
        promos = player_state.get("pending_promotions") or []
        if promos:
            return {"type": "promote", "piece_id": promos[0]["piece_id"], "piece": "q"}

        energy = float(player_state.get("my_energy", 0.0))
        kin = analyze_im_kinematics(player_state, bot_color)
        pool = generate_im_actions(player_state, bot_color, kin)
        scored: List[Tuple[float, dict]] = []
        for a in pool:
            sc = a["heuristic"]
            cat = a.get("category")
            if cat in (IM_ACT_PUNISH_ACTIVATING, IM_ACT_PUNISH_COOLDOWN, IM_ACT_DODGE_KING, IM_ACT_KING_STRIKE):
                sc += 1.4
            elif a["type"] == "wait" and energy < 8.5:
                sc += 1.8
            elif cat == IM_ACT_SPAWN_BUILDUP and a.get("piece") in ("q", "r"):
                sc += 1.3
            scored.append((sc, a))
        scored.sort(key=lambda item: item[0], reverse=True)
        if deterministic or len(scored) == 1:
            return scored[0][1]
        return self.rng.choice([a for _, a in scored[:2]])


if HAS_TORCH:
    class ClashIMActorCriticNet(nn.Module):
        """Compact Actor-Critic network for Clash Chess IM."""

        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(IM_INPUT_DIM, IM_H1)
            self.fc2 = nn.Linear(IM_H1, IM_H2)
            self.fc3 = nn.Linear(IM_H2, IM_H3)
            self.value_head = nn.Linear(IM_H3, 1)
            self.policy_head = nn.Linear(IM_H3, IM_NUM_ACTION_CATS)

        def forward(self, x):
            h = F.relu(self.fc1(x))
            h = F.relu(self.fc2(h))
            h = F.relu(self.fc3(h))
            val = torch.tanh(self.value_head(h)).squeeze(-1)
            logits = self.policy_head(h)
            return val, logits


def export_clash_im_json(weights_dict: dict, out_path: Path, games_trained: int) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "clash_im_actor_critic_v1",
        "elo_target": 2200,
        "architecture": [IM_INPUT_DIM, IM_H1, IM_H2, IM_H3, [1, IM_NUM_ACTION_CATS]],
        "policy_weight": float(weights_dict.get("policy_weight", 0.42)),
        "temperature": float(weights_dict.get("temperature", 0.14)),
        "games_trained": int(games_trained),
        "w1": weights_dict["w1"],
        "b1": weights_dict["b1"],
        "w2": weights_dict["w2"],
        "b2": weights_dict["b2"],
        "w3": weights_dict["w3"],
        "b3": weights_dict["b3"],
        "wv": weights_dict["wv"],
        "bv": float(weights_dict["bv"]),
        "wp": weights_dict["wp"],
        "bp": weights_dict["bp"],
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    size = out_path.stat().st_size
    if size >= MAX_EXPORT_BYTES:
        raise RuntimeError(f"Exported model {out_path} exceeds 15 MB limit ({size} bytes)")
    return out_path


def _torch_to_weights_dict(model, policy_weight: float = 0.42, temperature: float = 0.14) -> dict:
    with torch.no_grad():
        return {
            "policy_weight": policy_weight,
            "temperature": temperature,
            "w1": [[round(float(v), 4) for v in row] for row in model.fc1.weight.t().cpu().tolist()],
            "b1": [round(float(v), 4) for v in model.fc1.bias.cpu().tolist()],
            "w2": [[round(float(v), 4) for v in row] for row in model.fc2.weight.t().cpu().tolist()],
            "b2": [round(float(v), 4) for v in model.fc2.bias.cpu().tolist()],
            "w3": [[round(float(v), 4) for v in row] for row in model.fc3.weight.t().cpu().tolist()],
            "b3": [round(float(v), 4) for v in model.fc3.bias.cpu().tolist()],
            "wv": [round(float(v), 4) for v in model.value_head.weight.squeeze(0).cpu().tolist()],
            "bv": round(float(model.value_head.bias.item()), 4),
            "wp": [[round(float(v), 4) for v in row] for row in model.policy_head.weight.t().cpu().tolist()],
            "bp": [round(float(v), 4) for v in model.policy_head.bias.cpu().tolist()],
        }


def _load_weights_dict_into_torch(model, weights_dict: dict) -> None:
    with torch.no_grad():
        model.fc1.weight.copy_(torch.tensor(weights_dict["w1"], dtype=torch.float32).t())
        model.fc1.bias.copy_(torch.tensor(weights_dict["b1"], dtype=torch.float32))
        model.fc2.weight.copy_(torch.tensor(weights_dict["w2"], dtype=torch.float32).t())
        model.fc2.bias.copy_(torch.tensor(weights_dict["b2"], dtype=torch.float32))
        model.fc3.weight.copy_(torch.tensor(weights_dict["w3"], dtype=torch.float32).t())
        model.fc3.bias.copy_(torch.tensor(weights_dict["b3"], dtype=torch.float32))
        model.value_head.weight.copy_(torch.tensor([weights_dict["wv"]], dtype=torch.float32))
        model.value_head.bias.copy_(torch.tensor([float(weights_dict["bv"])], dtype=torch.float32))
        model.policy_head.weight.copy_(torch.tensor(weights_dict["wp"], dtype=torch.float32).t())
        model.policy_head.bias.copy_(torch.tensor(weights_dict["bp"], dtype=torch.float32))


def _copy_to_kaggle_working(paths: List[Path]) -> None:
    kaggle_dir = Path("/kaggle/working")
    if not kaggle_dir.exists() or not kaggle_dir.is_dir():
        return
    for p in paths:
        if p.exists():
            dst = kaggle_dir / p.name
            if dst.resolve() != p.resolve():
                shutil.copy2(p, dst)
                print(f"[Kaggle] Copied {p.name} -> {dst}", flush=True)


class SelfPlayClashIMAgent:
    """In-memory zero-cheat IM Actor-Critic agent for accelerated PPO training."""

    def __init__(self, weights_dict: dict, rng: random.Random):
        self.rng = rng
        self.load_from_dict(weights_dict)

    def load_from_dict(self, weights_dict: dict) -> None:
        self.w1 = weights_dict["w1"]
        self.b1 = weights_dict["b1"]
        self.w2 = weights_dict["w2"]
        self.b2 = weights_dict["b2"]
        self.w3 = weights_dict["w3"]
        self.b3 = weights_dict["b3"]
        self.wv = weights_dict["wv"]
        self.bv = float(weights_dict["bv"])
        self.wp = weights_dict["wp"]
        self.bp = weights_dict["bp"]
        self.policy_weight = float(weights_dict.get("policy_weight", 0.42))

    def forward_sparse(self, sparse_feats: List[Tuple[int, float]]) -> Tuple[float, List[float]]:
        h1 = list(self.b1)
        for idx, val in sparse_feats:
            row = self.w1[idx]
            if val == 1.0:
                for j in range(IM_H1):
                    h1[j] += row[j]
            else:
                for j in range(IM_H1):
                    h1[j] += row[j] * val
        for j in range(IM_H1):
            if h1[j] < 0.0:
                h1[j] = 0.0

        h2 = list(self.b2)
        for i in range(IM_H1):
            act = h1[i]
            if act > 0.0:
                row2 = self.w2[i]
                for j in range(IM_H2):
                    h2[j] += act * row2[j]
        for j in range(IM_H2):
            if h2[j] < 0.0:
                h2[j] = 0.0

        h3 = list(self.b3)
        for i in range(IM_H2):
            act = h2[i]
            if act > 0.0:
                row3 = self.w3[i]
                for j in range(IM_H3):
                    h3[j] += act * row3[j]
        for j in range(IM_H3):
            if h3[j] < 0.0:
                h3[j] = 0.0

        v_out = self.bv
        logits = list(self.bp)
        for j in range(IM_H3):
            act3 = h3[j]
            if act3 > 0.0:
                v_out += act3 * self.wv[j]
                rowp = self.wp[j]
                for k in range(IM_NUM_ACTION_CATS):
                    logits[k] += act3 * rowp[k]
        return math.tanh(v_out), logits

    def next_decision_delay(self, has_pending_promo: bool = False) -> float:
        if has_pending_promo:
            return self.rng.uniform(0.12, 0.18)
        return self.rng.uniform(0.22, 0.35)

    def choose_action_with_trace(
        self,
        player_state: dict,
        bot_color: str,
        temperature: float = 0.35,
    ) -> Tuple[dict, List[Tuple[int, float]], int, float, float]:
        promos = player_state.get("pending_promotions") or []
        if promos:
            return (
                {"type": "promote", "piece_id": promos[0]["piece_id"], "piece": "q", "category": IM_ACT_KING_STRIKE},
                [],
                IM_ACT_KING_STRIKE,
                0.0,
                0.0,
            )

        kin = analyze_im_kinematics(player_state, bot_color)
        feats = encode_im_clash_sparse(player_state, bot_color, kin)
        val_est, logits = self.forward_sparse(feats)
        mean_l = sum(logits) / IM_NUM_ACTION_CATS
        norm_logits = [_clamp(lg - mean_l, -2.5, 2.5) for lg in logits]

        # Softmax over categories for PPO log_prob
        max_lg = max(norm_logits)
        exps = [math.exp(lg - max_lg) for lg in norm_logits]
        denom = sum(exps)
        probs = [e / denom for e in exps]

        pool = generate_im_actions(player_state, bot_color, kin)
        scored = [(a["heuristic"] + self.policy_weight * norm_logits[a["category"]], a) for a in pool]
        scored.sort(key=lambda item: item[0], reverse=True)
        best_s = scored[0][0]

        cand = [(sc, a) for sc, a in scored[:4] if (best_s - sc) <= 0.75]
        if len(cand) <= 1 or temperature <= 0.01:
            chosen = scored[0][1]
        else:
            inv_t = 1.0 / temperature
            ws = [math.exp((sc - best_s) * inv_t) for sc, _ in cand]
            tot = sum(ws)
            pick = self.rng.random() * tot
            acc = 0.0
            chosen = cand[0][1]
            for w, (_, act) in zip(ws, cand):
                acc += w
                if pick <= acc:
                    chosen = act
                    break

        cat = chosen.get("category", IM_ACT_WAIT_BANK)
        logp = math.log(max(probs[cat], 1e-6))
        return chosen, feats, cat, logp, val_est


def _apply_bot_action(engine: ClashChessEngine, color: str, action: dict) -> bool:
    atype = action.get("type")
    if atype == "promote":
        return engine.promote_piece(color, action.get("piece_id", ""), action.get("piece", "q"))
    if atype == "spawn":
        return engine.spawn_piece(color, action.get("piece", "p"), int(action.get("row", 0)), int(action.get("col", 0))) is not None
    if atype == "move":
        to_sq = action.get("to")
        if isinstance(to_sq, (list, tuple)) and len(to_sq) == 2:
            return engine.move_piece(color, action.get("piece_id", ""), int(to_sq[0]), int(to_sq[1]))
    return False


def simulate_clash_im_match(
    white_bot,
    black_bot,
    max_sim_sec: float = MATCH_DURATION,
    train_color: Optional[str] = None,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[str, float, Dict[str, int], List[Tuple[List[Tuple[int, float]], int, float, float, float]]]:
    """Run one accelerated headless Clash Chess match with zero `time.sleep`."""
    engine = ClashChessEngine()
    engine.start()
    next_act = {"white": 0.25, "black": 0.25}
    orders_sent = {"white": 0, "black": 0}
    raw_trace: List[Tuple[List[Tuple[int, float]], int, float, float, float]] = []
    prev_mat_diff = 0.0

    dt = TICK_INTERVAL
    while engine.status == "playing" and engine.elapsed_time < max_sim_sec:
        engine.tick(dt)
        if engine.status != "playing":
            break

        for color, bot in (("white", white_bot), ("black", black_bot)):
            has_promo = any(p.color == color and p.state == "PROMOTING" for p in engine.pieces)
            if not has_promo and engine.elapsed_time + 1e-9 < next_act[color]:
                continue

            view = engine.get_state_for_player(color)
            if isinstance(bot, SelfPlayClashIMAgent) and (train_color is None or color == train_color):
                act, feats, cat, logp, val_est = bot.choose_action_with_trace(view, color)
                applied = _apply_bot_action(engine, color, act)
                if applied and act.get("type") in ("spawn", "move", "promote"):
                    orders_sent[color] += 1
                if feats:
                    scores = engine.get_material_scores()
                    opp = "black" if color == "white" else "white"
                    mat_diff = float(scores[color] - scores[opp])
                    shaped = 0.0
                    if color == train_color:
                        shaped = _clamp((mat_diff - prev_mat_diff) * 0.04, -0.3, 0.3)
                        prev_mat_diff = mat_diff
                    raw_trace.append((feats, cat, logp, val_est, shaped))
            else:
                act = bot.choose_action(view, color)
                applied = _apply_bot_action(engine, color, act)
                if applied and act.get("type") in ("spawn", "move", "promote"):
                    orders_sent[color] += 1

            next_act[color] = engine.elapsed_time + bot.next_decision_delay(has_pending_promo=has_promo)

    winner = engine.winner or "draw"
    sim_sec = max(1.0, engine.elapsed_time)

    samples: List[Tuple[List[Tuple[int, float]], int, float, float, float]] = []
    if train_color in ("white", "black") and raw_trace:
        z_final = 1.0 if winner == train_color else (-1.0 if winner in ("white", "black") else 0.0)
        gae = 0.0
        next_v = z_final
        for idx in range(len(raw_trace) - 1, -1, -1):
            feats, cat, logp, val_est, rew = raw_trace[idx]
            if idx == len(raw_trace) - 1:
                rew += z_final
            delta = rew + gamma * next_v - val_est
            gae = delta + gamma * gae_lambda * gae
            ret = max(-1.5, min(1.5, gae + val_est))
            samples.append((feats, cat, logp, ret, gae))
            next_v = val_est
        samples.reverse()

    return winner, sim_sec, orders_sent, samples


def _update_sparse_python_im(
    weights_dict: dict,
    samples: List[Tuple[List[Tuple[int, float]], int, float, float, float]],
    lr: float = 0.002,
) -> float:
    if not samples:
        return 0.0
    total_loss = 0.0
    w1, b1 = weights_dict["w1"], weights_dict["b1"]
    w2, b2 = weights_dict["w2"], weights_dict["b2"]
    w3, b3 = weights_dict["w3"], weights_dict["b3"]
    wv = weights_dict["wv"]
    wp = weights_dict["wp"]
    bp = weights_dict["bp"]
    step = lr / max(1, len(samples))

    for feats, cat, _, ret, adv in samples:
        h1 = list(b1)
        for idx, val in feats:
            row = w1[idx]
            for j in range(IM_H1):
                h1[j] += row[j] * val
        h1 = [x if x > 0.0 else 0.0 for x in h1]

        h2 = list(b2)
        for i in range(IM_H1):
            a = h1[i]
            if a > 0.0:
                row2 = w2[i]
                for j in range(IM_H2):
                    h2[j] += a * row2[j]
        h2 = [x if x > 0.0 else 0.0 for x in h2]

        h3 = list(b3)
        for i in range(IM_H2):
            a = h2[i]
            if a > 0.0:
                row3 = w3[i]
                for j in range(IM_H3):
                    h3[j] += a * row3[j]
        h3 = [x if x > 0.0 else 0.0 for x in h3]

        v_raw = float(weights_dict["bv"])
        for j in range(IM_H3):
            v_raw += h3[j] * wv[j]
        v_pred = math.tanh(v_raw)
        v_err = v_pred - ret
        total_loss += v_err * v_err
        dv = 2.0 * v_err * (1.0 - v_pred * v_pred) * step
        weights_dict["bv"] = max(-2.0, min(2.0, float(weights_dict["bv"]) - dv))
        for j in range(IM_H3):
            if h3[j] > 0.0:
                wv[j] = max(-2.0, min(2.0, wv[j] - dv * h3[j]))

        dp = -_clamp(adv, -1.0, 1.0) * step * 0.4
        bp[cat] = max(-3.0, min(3.0, bp[cat] - dp))
        for j in range(IM_H3):
            if h3[j] > 0.0:
                wp[j][cat] = max(-2.0, min(2.0, wp[j][cat] - dp * h3[j]))
    return total_loss / len(samples)


def train(
    games: int = 5000,
    checkpoint_every: int = 500,
    lr: float = 7e-4,
    batch_size: int = 128,
    resume_path: Optional[Path] = None,
    seed: int = 2200,
) -> None:
    rng = random.Random(seed)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    start_game = 0
    weights_dict = _build_precalibrated_clash_im_weights(seed)

    device = None
    model = None
    optimizer = None
    if HAS_TORCH:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = ClashIMActorCriticNet().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        print(f"[Clash IM Trainer] PyTorch active on device={device}", flush=True)
    else:
        print("[Clash IM Trainer] PyTorch unavailable locally -> pure-Python fallback mode", flush=True)

    if resume_path and resume_path.exists():
        if resume_path.suffix == ".pt" and HAS_TORCH and model is not None:
            ckpt = torch.load(resume_path, map_location=device)
            model.load_state_dict(ckpt["model_state_dict"])
            if "optimizer_state_dict" in ckpt and optimizer is not None:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_game = int(ckpt.get("games_trained", 0))
            weights_dict = _torch_to_weights_dict(model)
        else:
            with resume_path.open("r", encoding="utf-8") as f:
                weights_dict = json.load(f)
            start_game = int(weights_dict.get("games_trained", 0))
            if HAS_TORCH and model is not None:
                _load_weights_dict_into_torch(model, weights_dict)
        print(f"[Clash IM Trainer] Resumed from {resume_path} at game {start_game}", flush=True)
    elif HAS_TORCH and model is not None:
        _load_weights_dict_into_torch(model, weights_dict)

    agent = SelfPlayClashIMAgent(weights_dict, rng)
    opp_peer = SelfPlayClashIMAgent(weights_dict, rng)
    opp_nerveux = NerveuxClashBot(rng)
    opp_equilibre = EquilibreClashBot(rng)
    opp_stratege = StrategeClashBot(rng)
    opp_amateur = ClashBot(AMATEUR_CLASH_MODEL_PATH, rng=rng)

    replay: deque = deque(maxlen=40000)
    wins_w = wins_b = draws = 0
    total_sim_sec = 0.0
    total_orders = 0
    recent_loss = 0.0
    t_start = time.time()

    for g_idx in range(start_game + 1, start_game + games + 1):
        im_color = "white" if (g_idx % 2 == 1) else "black"
        r_pick = rng.random()
        # Curriculum: 35% vs heuristic/Amateur opponents, 65% pure self-play
        if r_pick < 0.10:
            opponent = opp_nerveux
        elif r_pick < 0.20:
            opponent = opp_equilibre
        elif r_pick < 0.28:
            opponent = opp_stratege
        elif r_pick < 0.35:
            opponent = opp_amateur
        else:
            opponent = opp_peer

        white_b, black_b = (agent, opponent) if im_color == "white" else (opponent, agent)
        winner, sim_sec, orders, samples = simulate_clash_im_match(
            white_b,
            black_b,
            train_color=im_color,
        )
        if winner == "white":
            wins_w += 1
        elif winner == "black":
            wins_b += 1
        else:
            draws += 1
        total_sim_sec += sim_sec
        total_orders += orders[im_color]
        replay.extend(samples)

        if HAS_TORCH and model is not None and optimizer is not None and len(replay) >= batch_size:
            batch = rng.sample(list(replay), batch_size)
            if HAS_NUMPY:
                x_np = np.zeros((batch_size, IM_INPUT_DIM), dtype=np.float32)
                y_cat = np.zeros((batch_size,), dtype=np.int64)
                y_logp = np.zeros((batch_size,), dtype=np.float32)
                y_ret = np.zeros((batch_size,), dtype=np.float32)
                y_adv = np.zeros((batch_size,), dtype=np.float32)
                for bi, (feats, cat, logp, ret, adv) in enumerate(batch):
                    for idx, val in feats:
                        x_np[bi, idx] = val
                    y_cat[bi] = cat
                    y_logp[bi] = logp
                    y_ret[bi] = ret
                    y_adv[bi] = adv
                xt = torch.from_numpy(x_np).to(device)
                yc = torch.from_numpy(y_cat).to(device)
                yo = torch.from_numpy(y_logp).to(device)
                yr = torch.from_numpy(y_ret).to(device)
                ya = torch.from_numpy(y_adv).to(device)
            else:
                xt = torch.zeros((batch_size, IM_INPUT_DIM), dtype=torch.float32, device=device)
                yc = torch.tensor([b[1] for b in batch], dtype=torch.long, device=device)
                yo = torch.tensor([b[2] for b in batch], dtype=torch.float32, device=device)
                yr = torch.tensor([b[3] for b in batch], dtype=torch.float32, device=device)
                ya = torch.tensor([b[4] for b in batch], dtype=torch.float32, device=device)
                for bi, (feats, _, _, _, _) in enumerate(batch):
                    for idx, val in feats:
                        xt[bi, idx] = val

            ya = (ya - ya.mean()) / (ya.std() + 1e-6)
            model.train()
            optimizer.zero_grad()
            pred_v, logits = model(xt)
            log_probs = F.log_softmax(logits, dim=-1)
            new_lp = log_probs.gather(1, yc.unsqueeze(1)).squeeze(1)
            ratio = torch.exp(torch.clamp(new_lp - yo, -10.0, 10.0))
            surr1 = ratio * ya
            surr2 = torch.clamp(ratio, 0.8, 1.2) * ya
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(pred_v, yr)
            entropy = -(torch.exp(log_probs) * log_probs).sum(dim=-1).mean()
            loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
            recent_loss = float(loss.item())

            if g_idx % 25 == 0:
                weights_dict = _torch_to_weights_dict(model)
                agent.load_from_dict(weights_dict)
            if g_idx % 100 == 0:
                opp_peer.load_from_dict(weights_dict)
        else:
            recent_loss = _update_sparse_python_im(weights_dict, samples, lr=lr)

        played = g_idx - start_game
        if played % 50 == 0 or g_idx == start_game + games:
            elapsed = time.time() - t_start
            avg_dur = total_sim_sec / max(1, played)
            apm = (total_orders / max(1e-3, total_sim_sec)) * 60.0
            print(
                f"[Clash IM SelfPlay] games={g_idx} W/B/D={wins_w}/{wins_b}/{draws} "
                f"avg_dur={avg_dur:.1f}s APM={apm:.1f} loss={recent_loss:.4f} elapsed={elapsed:.1f}s",
                flush=True,
            )

        if checkpoint_every > 0 and g_idx % checkpoint_every == 0:
            if HAS_TORCH and model is not None and optimizer is not None:
                weights_dict = _torch_to_weights_dict(model)
                ckpt_pt = CKPT_DIR / f"clash_im_ckpt_{g_idx}.pt"
                torch.save(
                    {
                        "games_trained": g_idx,
                        "policy_weight": 0.42,
                        "temperature": 0.14,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                    },
                    ckpt_pt,
                )
            ckpt_json = CKPT_DIR / f"clash_im_ckpt_{g_idx}.json"
            export_clash_im_json(weights_dict, ckpt_json, g_idx)
            print(f"[Clash IM Checkpoint] Saved {ckpt_json.name} ({ckpt_json.stat().st_size / 1024:.0f} KB)", flush=True)

    final_games = start_game + games
    exported_paths: List[Path] = []
    if HAS_TORCH and model is not None:
        weights_dict = _torch_to_weights_dict(model)
        IM_CLASH_PT_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "games_trained": final_games,
                "policy_weight": 0.42,
                "temperature": 0.14,
                "model_state_dict": model.state_dict(),
            },
            IM_CLASH_PT_PATH,
        )
        exported_paths.append(IM_CLASH_PT_PATH)
        print(f"[Clash IM Export] Saved {IM_CLASH_PT_PATH} ({IM_CLASH_PT_PATH.stat().st_size / 1024:.0f} KB)", flush=True)

    export_clash_im_json(weights_dict, IM_CLASH_MODEL_PATH, final_games)
    exported_paths.append(IM_CLASH_MODEL_PATH)
    print(f"[Clash IM Export] Saved {IM_CLASH_MODEL_PATH} ({IM_CLASH_MODEL_PATH.stat().st_size / 1024:.0f} KB)", flush=True)

    _copy_to_kaggle_working(exported_paths)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Clash Chess International Master (~2200–2400 Elo) bot.")
    parser.add_argument("--games", type=int, default=5000, help="Number of self-play games.")
    parser.add_argument("--checkpoint-every", type=int, default=500, help="Checkpoint interval in games.")
    parser.add_argument("--lr", type=float, default=7e-4, help="Learning rate.")
    parser.add_argument("--batch-size", type=int, default=128, help="PyTorch PPO mini-batch size.")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint (.pt or .json) to resume from.")
    parser.add_argument("--seed", type=int, default=2200, help="Random seed.")
    parser.add_argument(
        "--precalibrate-only",
        action="store_true",
        help="Generate initial playable models/clash_bot_2200.json weights and exit.",
    )
    args = parser.parse_args()

    if args.precalibrate_only:
        path = create_precalibrated_clash_im_model(IM_CLASH_MODEL_PATH)
        print(f"[Clash IM Precalibrate] Wrote {path} ({path.stat().st_size / 1024:.0f} KB)", flush=True)
        _copy_to_kaggle_working([path])
        return

    resume_path = Path(args.resume) if args.resume else None
    train(
        games=args.games,
        checkpoint_every=args.checkpoint_every,
        lr=args.lr,
        batch_size=args.batch_size,
        resume_path=resume_path,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
