"""Headless Self-Play PPO / Actor-Critic trainer for Clash Chess Amateur (~1200 Elo).

Features:
- Uses `ClashChessEngine` directly so training matches production rules 1:1
  (20 max energy, x1/x2/x3 phases, costs, speeds, cooldowns, stationary-capture
  vs moving-hierarchy collisions, airborne knights, free promotion).
- Enforces strict anti-cheat isolation: agents observe ONLY the sanitized
  `engine.get_state_for_player(color)` payload (never opponent energy or targets).
- Supports PyTorch (`cuda` GPU on Colab/Kaggle or `cpu`, exporting `.pt` + `.json`)
  and automatic NumPy fallback when PyTorch is absent locally (< 5 MB models).
"""

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from clash_bot import (
    ACTION_WAIT_BANK,
    DEFAULT_MODEL_PATH,
    DEFAULT_PT_PATH,
    HIDDEN1_DIM,
    HIDDEN2_DIM,
    INPUT_DIM,
    NUM_ACTION_CATEGORIES,
    _analyze_kinematics,
    _clamp,
    create_precalibrated_model,
    encode_clash_sparse_features,
    generate_structured_actions,
)
from clash_chess import (
    MATCH_DURATION,
    MATERIAL_SCORE,
    PHASE_2X_START,
    PHASE_3X_START,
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


def _softmax(logits: List[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    tot = sum(exps) or 1.0
    return [e / tot for e in exps]


class SelfPlayClashAgent:
    """In-memory Actor-Critic training agent executing zero-cheat decisions."""

    def __init__(self, weights_dict: dict, rng: random.Random):
        self.rng = rng
        self.w1 = weights_dict["w1"]
        self.b1 = weights_dict["b1"]
        self.w2 = weights_dict["w2"]
        self.b2 = weights_dict["b2"]
        self.wv = weights_dict["wv"]
        self.bv = float(weights_dict["bv"])
        self.wp = weights_dict["wp"]
        self.bp = weights_dict["bp"]
        self.policy_weight = float(weights_dict.get("policy_weight", 0.42))

    def forward_sparse(self, sparse_feats: List[Tuple[int, float]]) -> Tuple[float, List[float]]:
        h1 = list(self.b1)
        w1 = self.w1
        for idx, val in sparse_feats:
            row = w1[idx]
            if val == 1.0:
                for j in range(HIDDEN1_DIM):
                    h1[j] += row[j]
            else:
                for j in range(HIDDEN1_DIM):
                    h1[j] += row[j] * val

        for j in range(HIDDEN1_DIM):
            if h1[j] < 0.0:
                h1[j] = 0.0

        h2 = list(self.b2)
        w2 = self.w2
        for i in range(HIDDEN1_DIM):
            act = h1[i]
            if act > 0.0:
                row2 = w2[i]
                for j in range(HIDDEN2_DIM):
                    h2[j] += act * row2[j]

        v_out = self.bv
        logits = list(self.bp)
        wv = self.wv
        wp = self.wp
        for j in range(HIDDEN2_DIM):
            act2 = h2[j]
            if act2 > 0.0:
                v_out += act2 * wv[j]
                rowp = wp[j]
                for k in range(NUM_ACTION_CATEGORIES):
                    logits[k] += act2 * rowp[k]

        return math.tanh(v_out), logits

    def select_training_action(
        self,
        player_state: dict,
        bot_color: str,
        exploration_eps: float = 0.14,
    ) -> Tuple[dict, List[Tuple[int, float]], float, float]:
        """Return (chosen_action, sparse_feats, value_est, old_log_prob)."""
        pending_promos = player_state.get("pending_promotions") or []
        if pending_promos:
            return (
                {
                    "type": "promote",
                    "piece_id": pending_promos[0]["piece_id"],
                    "piece": "q",
                    "category": 5,
                },
                [],
                0.0,
                0.0,
            )

        kinematics = _analyze_kinematics(player_state, bot_color)
        sparse_feats = encode_clash_sparse_features(player_state, bot_color, kinematics)
        v_est, logits = self.forward_sparse(sparse_feats)

        probs = _softmax(logits)
        mean_l = sum(logits) / NUM_ACTION_CATEGORIES
        norm_logits = [_clamp(lg - mean_l, -2.5, 2.5) for lg in logits]

        quest_pool = generate_structured_actions(player_state, bot_color, kinematics)
        scored: List[Tuple[float, dict]] = []
        for act in quest_pool:
            cat = act["category"]
            sc = act["heuristic"] + self.policy_weight * norm_logits[cat]
            scored.append((sc, act))

        scored.sort(key=lambda item: item[0], reverse=True)
        best_sc = scored[0][0]

        if self.rng.random() < exploration_eps and len(scored) > 1:
            top_pool = [item for item in scored[:5] if (best_sc - item[0]) <= 2.4]
            chosen = self.rng.choice(top_pool or scored[:1])[1]
        else:
            top_pool = [item for item in scored[:4] if (best_sc - item[0]) <= 0.85]
            if len(top_pool) <= 1:
                chosen = scored[0][1]
            else:
                ws = [math.exp((sc - best_sc) / 0.45) for sc, _ in top_pool]
                tot = sum(ws)
                pick = self.rng.random() * tot
                acc = 0.0
                chosen = top_pool[0][1]
                for w, (_, act) in zip(ws, top_pool):
                    acc += w
                    if pick <= acc:
                        chosen = act
                        break

        cat = chosen["category"]
        old_log_prob = math.log(max(1e-6, probs[cat]))
        return chosen, sparse_feats, v_est, old_log_prob


def _apply_engine_action(engine: ClashChessEngine, color: str, action: dict) -> None:
    kind = action["type"]
    if kind == "promote":
        engine.promote_piece(color, action["piece_id"], action.get("piece", "q"))
    elif kind == "spawn":
        engine.spawn_piece(color, action["piece"], action["row"], action["col"])
    elif kind == "move":
        engine.move_piece(color, action["piece_id"], action["to"][0], action["to"][1])


def _visible_material_diff(player_state: dict, color: str) -> float:
    my_pts = 0.0
    opp_pts = 0.0
    for p in player_state.get("pieces", []):
        val = float(MATERIAL_SCORE.get(p["type"], 0))
        if p["color"] == color:
            my_pts += val
        else:
            opp_pts += val
    return my_pts - opp_pts


def simulate_headless_clash_game(
    agent: SelfPlayClashAgent,
    rng: random.Random,
    decision_interval: float = 0.52,
    sim_dt: float = 0.05,
    gamma: float = 0.99,
    gae_lambda: float = 0.85,
) -> Tuple[str, float, List[Tuple[List[Tuple[int, float]], int, float, float, float]]]:
    """Play one fast headless real-time Clash Chess match via ClashChessEngine.

    Returns (winner, sim_elapsed_sec, ppo_transitions) where each transition is
    (sparse_feats, action_category, old_log_prob, target_value, advantage).
    """
    engine = ClashChessEngine()
    engine.start()

    next_order_t = {
        "white": rng.uniform(0.15, 0.45),
        "black": rng.uniform(0.15, 0.45),
    }

    # Per-side trajectories: list of (feats, cat, log_prob, v_est, prev_mat_diff)
    trajectories: Dict[str, List[Tuple[List[Tuple[int, float]], int, float, float, float]]] = {
        "white": [],
        "black": [],
    }
    prev_mat = {"white": 0.0, "black": 0.0}

    while engine.status == "playing" and engine.elapsed_time < MATCH_DURATION - 1e-6:
        # Handle free pawn promotions and scheduled decisions at current sim timestamp
        for color in ("white", "black"):
            if engine.status != "playing":
                break
            has_promo = any(
                p.color == color and p.state == "PROMOTING" for p in engine.pieces
            )
            if has_promo or engine.elapsed_time + 1e-9 >= next_order_t[color]:
                # STRICT ZERO-CHEAT: agent receives ONLY sanitized get_state_for_player(color)
                player_view = engine.get_state_for_player(color)
                mat_now = _visible_material_diff(player_view, color)
                action, feats, v_est, log_prob = agent.select_training_action(
                    player_view, color
                )
                if feats:
                    step_r = (mat_now - prev_mat[color]) * 0.035
                    trajectories[color].append((feats, action["category"], log_prob, v_est, step_r))
                prev_mat[color] = mat_now

                _apply_engine_action(engine, color, action)
                jitter = rng.uniform(0.85, 1.25)
                next_order_t[color] = engine.elapsed_time + decision_interval * jitter

        if engine.status != "playing":
            break

        # Fast-forward cleanly across idle waiting periods when no piece is moving/activating/cooling
        any_active_timer = any(
            p.state in ("MOVING", "ACTIVATING", "COOLDOWN") for p in engine.pieces
        )
        next_event_t = min(next_order_t["white"], next_order_t["black"], MATCH_DURATION)
        if any_active_timer:
            step = min(sim_dt, max(0.005, next_event_t - engine.elapsed_time))
        else:
            # Skip straight to next bot order or phase boundary cleanly
            t_cur = engine.elapsed_time
            phase_bound = PHASE_2X_START if t_cur < PHASE_2X_START else (
                PHASE_3X_START if t_cur < PHASE_3X_START else MATCH_DURATION
            )
            step = max(sim_dt, min(next_event_t, phase_bound) - t_cur)

        engine.tick(step)

    winner = engine.winner or "draw"
    ppo_samples: List[Tuple[List[Tuple[int, float]], int, float, float, float]] = []

    for color in ("white", "black"):
        traj = trajectories[color]
        if not traj:
            continue
        if winner == color:
            z_final = 1.0
        elif winner == "draw":
            # Mild tie-breaker signal from final material difference
            z_final = math.tanh(prev_mat[color] / 12.0) * 0.25
        else:
            z_final = -1.0

        # Compute GAE advantages & TD(lambda) value targets backwards
        n = len(traj)
        adv_list = [0.0] * n
        ret_list = [0.0] * n
        gae = 0.0
        next_val = z_final

        for i in range(n - 1, -1, -1):
            feats_i, cat_i, logp_i, v_i, r_i = traj[i]
            if i == n - 1:
                reward = r_i + z_final
                next_v = 0.0
            else:
                reward = r_i
                next_v = next_val
            delta = reward + gamma * next_v - v_i
            gae = delta + gamma * gae_lambda * gae
            adv_list[i] = gae
            ret_list[i] = max(-1.0, min(1.0, 0.70 * (v_i + gae) + 0.30 * z_final))
            next_val = v_i

        for i in range(n):
            feats_i, cat_i, logp_i, _, _ = traj[i]
            ppo_samples.append((feats_i, cat_i, logp_i, ret_list[i], adv_list[i]))

    return winner, engine.elapsed_time, ppo_samples


if HAS_TORCH:
    class ClashActorCriticNet(nn.Module):
        """Compact PyTorch Actor-Critic (908 -> 64 -> 32 -> Value + 8 Policy Logits)."""

        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(INPUT_DIM, HIDDEN1_DIM)
            self.fc2 = nn.Linear(HIDDEN1_DIM, HIDDEN2_DIM)
            self.value_head = nn.Linear(HIDDEN2_DIM, 1)
            self.policy_head = nn.Linear(HIDDEN2_DIM, NUM_ACTION_CATEGORIES)

        def forward(self, x):
            h1 = torch.relu(self.fc1(x))
            h2 = torch.relu(self.fc2(h1))
            val = torch.tanh(self.value_head(h2)).squeeze(-1)
            logits = self.policy_head(h2)
            return val, logits


class TorchPPOBackend:
    """PyTorch CUDA/CPU PPO trainer exporting both .json and .pt weights (< 5 MB)."""

    def __init__(self, weights_dict: dict, lr: float):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ClashActorCriticNet().to(self.device)
        self.load_from_dict(weights_dict)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)

    def load_from_dict(self, data: dict) -> None:
        with torch.no_grad():
            self.model.fc1.weight.copy_(torch.tensor(data["w1"], dtype=torch.float32).t())
            self.model.fc1.bias.copy_(torch.tensor(data["b1"], dtype=torch.float32))
            self.model.fc2.weight.copy_(torch.tensor(data["w2"], dtype=torch.float32).t())
            self.model.fc2.bias.copy_(torch.tensor(data["b2"], dtype=torch.float32))
            self.model.value_head.weight.copy_(torch.tensor(data["wv"], dtype=torch.float32).unsqueeze(0))
            self.model.value_head.bias.copy_(torch.tensor([float(data["bv"])], dtype=torch.float32))
            self.model.policy_head.weight.copy_(torch.tensor(data["wp"], dtype=torch.float32).t())
            self.model.policy_head.bias.copy_(torch.tensor(data["bp"], dtype=torch.float32))

    def train_ppo_batch(
        self,
        samples: List[Tuple[List[Tuple[int, float]], int, float, float, float]],
        batch_size: int = 256,
        epochs: int = 3,
        clip_eps: float = 0.2,
    ) -> float:
        if not samples:
            return 0.0
        self.model.train()
        n = len(samples)
        x_dense = torch.zeros((n, INPUT_DIM), dtype=torch.float32)
        acts = torch.empty((n,), dtype=torch.long)
        old_logp = torch.empty((n,), dtype=torch.float32)
        returns = torch.empty((n,), dtype=torch.float32)
        advs = torch.empty((n,), dtype=torch.float32)

        for i, (feats, cat, lp, ret, adv) in enumerate(samples):
            for idx, val in feats:
                x_dense[i, idx] = val
            acts[i] = cat
            old_logp[i] = lp
            returns[i] = ret
            advs[i] = adv

        adv_std = advs.std().clamp(min=1e-5)
        advs = (advs - advs.mean()) / adv_std

        x_dense = x_dense.to(self.device)
        acts = acts.to(self.device)
        old_logp = old_logp.to(self.device)
        returns = returns.to(self.device)
        advs = advs.to(self.device)

        total_loss = 0.0
        steps = 0
        for _ in range(epochs):
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                self.optimizer.zero_grad()
                vals, logits = self.model(x_dense[idx])
                log_probs = F.log_softmax(logits, dim=-1)
                probs = log_probs.exp()
                chosen_logp = log_probs.gather(1, acts[idx].unsqueeze(1)).squeeze(1)

                ratio = torch.exp(chosen_logp - old_logp[idx])
                surr1 = ratio * advs[idx]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advs[idx]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = 0.5 * F.mse_loss(vals, returns[idx])
                entropy = -(probs * log_probs).sum(dim=-1).mean()
                loss = policy_loss + value_loss - 0.01 * entropy

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                total_loss += float(loss.item())
                steps += 1

        return total_loss / max(1, steps)

    def export_weights_dict(self, games_trained: int) -> dict:
        self.model.eval()
        with torch.no_grad():
            w1 = self.model.fc1.weight.detach().cpu().t().tolist()
            b1 = self.model.fc1.bias.detach().cpu().tolist()
            w2 = self.model.fc2.weight.detach().cpu().t().tolist()
            b2 = self.model.fc2.bias.detach().cpu().tolist()
            wv = self.model.value_head.weight.detach().cpu().squeeze(0).tolist()
            bv = float(self.model.value_head.bias.detach().cpu().item())
            wp = self.model.policy_head.weight.detach().cpu().t().tolist()
            bp = self.model.policy_head.bias.detach().cpu().tolist()
        return _package_weights_dict(w1, b1, w2, b2, wv, bv, wp, bp, games_trained)

    def save_pt(self, pt_path: Path, games_trained: int) -> None:
        pt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "games_trained": games_trained,
                "architecture": [INPUT_DIM, HIDDEN1_DIM, HIDDEN2_DIM, [1, NUM_ACTION_CATEGORIES]],
            },
            pt_path,
        )


class NumpyPPOBackend:
    """Pure NumPy PPO / Actor-Critic trainer fallback for local CPU training."""

    def __init__(self, weights_dict: dict, lr: float):
        self.device = "cpu (numpy)"
        self.lr = lr
        self.w1 = np.array(weights_dict["w1"], dtype=np.float32)
        self.b1 = np.array(weights_dict["b1"], dtype=np.float32)
        self.w2 = np.array(weights_dict["w2"], dtype=np.float32)
        self.b2 = np.array(weights_dict["b2"], dtype=np.float32)
        self.wv = np.array(weights_dict["wv"], dtype=np.float32).reshape(HIDDEN2_DIM, 1)
        self.bv = np.array([float(weights_dict["bv"])], dtype=np.float32)
        self.wp = np.array(weights_dict["wp"], dtype=np.float32)
        self.bp = np.array(weights_dict["bp"], dtype=np.float32)

        self.t = 0
        self.params = [self.w1, self.b1, self.w2, self.b2, self.wv, self.bv, self.wp, self.bp]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]

    def train_ppo_batch(
        self,
        samples: List[Tuple[List[Tuple[int, float]], int, float, float, float]],
        batch_size: int = 256,
        epochs: int = 3,
        clip_eps: float = 0.2,
    ) -> float:
        if not samples:
            return 0.0
        n = len(samples)
        x_all = np.zeros((n, INPUT_DIM), dtype=np.float32)
        acts_all = np.zeros((n,), dtype=np.int64)
        old_lp_all = np.zeros((n,), dtype=np.float32)
        ret_all = np.zeros((n, 1), dtype=np.float32)
        adv_all = np.zeros((n,), dtype=np.float32)

        for i, (feats, cat, lp, ret, adv) in enumerate(samples):
            for idx, val in feats:
                x_all[i, idx] = val
            acts_all[i] = cat
            old_lp_all[i] = lp
            ret_all[i, 0] = ret
            adv_all[i] = adv

        adv_std = max(1e-5, float(np.std(adv_all)))
        adv_all = (adv_all - float(np.mean(adv_all))) / adv_std

        total_loss = 0.0
        steps = 0
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for _ in range(epochs):
            perm = np.random.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                xb = x_all[idx]
                ab = acts_all[idx]
                olp = old_lp_all[idx]
                rb = ret_all[idx]
                advb = adv_all[idx]
                bs = float(xb.shape[0])

                z1 = xb @ self.w1 + self.b1
                h1 = np.maximum(0.0, z1)
                z2 = h1 @ self.w2 + self.b2
                h2 = np.maximum(0.0, z2)

                zv = h2 @ self.wv + self.bv
                val_pred = np.tanh(zv)
                logits = h2 @ self.wp + self.bp
                logits_shift = logits - np.max(logits, axis=1, keepdims=True)
                exp_l = np.exp(logits_shift)
                probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
                log_probs = np.log(np.clip(probs, 1e-7, 1.0))

                chosen_lp = log_probs[np.arange(xb.shape[0]), ab]
                ratio = np.exp(chosen_lp - olp)
                clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                surr1 = ratio * advb
                surr2 = clipped * advb
                use_unclipped = (surr1 <= surr2) | ((ratio >= 1.0 - clip_eps) & (ratio <= 1.0 + clip_eps))

                val_diff = val_pred - rb
                v_loss = 0.5 * float(np.mean(val_diff ** 2))
                p_loss = -float(np.mean(np.minimum(surr1, surr2)))
                ent = -float(np.mean(np.sum(probs * log_probs, axis=1)))
                total_loss += v_loss + p_loss - 0.01 * ent
                steps += 1

                # Backprop gradients: Value head
                dzv = (val_diff / bs) * (1.0 - val_pred ** 2)
                gwv = h2.T @ dzv
                gbv = np.sum(dzv, axis=0)

                # Backprop gradients: Policy head (clipped surrogate + entropy bonus)
                d_chosen_lp = np.where(use_unclipped, -(advb * ratio) / bs, 0.0)
                one_hot = np.zeros_like(probs)
                one_hot[np.arange(xb.shape[0]), ab] = 1.0
                # d(p_loss)/d(logits) = sum_j d_lp * (1_{j==a} - probs)
                d_logits_p = d_chosen_lp[:, None] * (one_hot - probs)
                # Entropy reg gradient (-0.01 * d(-sum p log p)/dz)
                d_logits_e = (0.01 / bs) * probs * (log_probs + np.sum(probs * (-log_probs), axis=1, keepdims=True))
                d_logits = d_logits_p + d_logits_e

                gwp = h2.T @ d_logits
                gbp = np.sum(d_logits, axis=0)

                dh2 = (dzv @ self.wv.T) + (d_logits @ self.wp.T)
                dz2 = dh2 * (z2 > 0.0)
                gw2 = h1.T @ dz2
                gb2 = np.sum(dz2, axis=0)

                dh1 = dz2 @ self.w2.T
                dz1 = dh1 * (z1 > 0.0)
                gw1 = xb.T @ dz1
                gb1 = np.sum(dz1, axis=0)

                grads = [gw1, gb1, gw2, gb2, gwv, gbv, gwp, gbp]
                self.t += 1
                for p, g, m, v in zip(self.params, grads, self.m, self.v):
                    np.clip(g, -1.0, 1.0, out=g)
                    m[:] = beta1 * m + (1.0 - beta1) * g
                    v[:] = beta2 * v + (1.0 - beta2) * (g * g)
                    m_hat = m / (1.0 - beta1 ** self.t)
                    v_hat = v / (1.0 - beta2 ** self.t)
                    p -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

        return total_loss / max(1, steps)

    def export_weights_dict(self, games_trained: int) -> dict:
        return _package_weights_dict(
            self.w1.tolist(),
            self.b1.tolist(),
            self.w2.tolist(),
            self.b2.tolist(),
            self.wv.reshape(-1).tolist(),
            float(self.bv[0]),
            self.wp.tolist(),
            self.bp.tolist(),
            games_trained,
        )


def _round_mat(mat, dec: int = 4):
    return [[round(float(x), dec) for x in row] for row in mat]


def _round_vec(vec, dec: int = 4):
    return [round(float(x), dec) for x in vec]


def _package_weights_dict(w1, b1, w2, b2, wv, bv, wp, bp, games_trained: int) -> dict:
    policy_weight = round(min(0.55, 0.40 + 0.15 * min(1.0, games_trained / 1000.0)), 3)
    return {
        "format": "clash_actor_critic_v1",
        "elo_target": 1200,
        "architecture": [INPUT_DIM, HIDDEN1_DIM, HIDDEN2_DIM, [1, NUM_ACTION_CATEGORIES]],
        "policy_weight": policy_weight,
        "temperature": 0.34,
        "blunder_margin": 0.65,
        "games_trained": int(games_trained),
        "w1": _round_mat(w1, 4),
        "b1": _round_vec(b1, 4),
        "w2": _round_mat(w2, 4),
        "b2": _round_vec(b2, 4),
        "wv": _round_vec(wv, 4),
        "bv": round(float(bv), 4),
        "wp": _round_mat(wp, 4),
        "bp": _round_vec(bp, 4),
    }


def save_json_weights(weights_dict: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(weights_dict, f, separators=(",", ":"))


def load_initial_weights(resume_path: Optional[Path], target_output: Path) -> dict:
    if resume_path and resume_path.exists():
        if resume_path.suffix == ".pt" and HAS_TORCH:
            ckpt = torch.load(resume_path, map_location="cpu")
            base = (
                json.loads(target_output.read_text(encoding="utf-8"))
                if target_output.exists()
                else json.loads(create_precalibrated_model(target_output).read_text(encoding="utf-8"))
            )
            tb = TorchPPOBackend(base, lr=1e-3)
            tb.model.load_state_dict(ckpt["model_state_dict"])
            return tb.export_weights_dict(ckpt.get("games_trained", 0))
        with resume_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    if not target_output.exists():
        create_precalibrated_model(target_output)
    with target_output.open("r", encoding="utf-8") as f:
        return json.load(f)


def train_self_play(args: argparse.Namespace) -> None:
    output_path = Path(args.output)
    pt_output_path = Path(args.pt_output)
    ckpt_dir = output_path.parent / "checkpoints"

    if args.init_only or args.precalibrate_only:
        created = create_precalibrated_model(output_path)
        size_kb = created.stat().st_size / 1024.0
        print(f"Pre-calibrated model saved to {created} ({size_kb:.1f} KB)")
        return

    resume_path = Path(args.resume) if args.resume else None
    weights_dict = load_initial_weights(resume_path, output_path)
    start_games = int(weights_dict.get("games_trained", 0))

    if HAS_TORCH:
        backend = TorchPPOBackend(weights_dict, lr=args.lr)
        device_label = f"PyTorch ({backend.device})"
    elif HAS_NUMPY:
        backend = NumpyPPOBackend(weights_dict, lr=args.lr)
        device_label = "NumPy (cpu)"
    else:
        raise RuntimeError("PyTorch or NumPy is required to run Clash Chess self-play training.")

    print(
        f"Starting Clash Chess Self-Play PPO | Backend: {device_label} | "
        f"Target games: {args.games} | Decision step: {args.decision_interval}s | "
        f"Checkpoint every: {args.checkpoint_every}"
    )

    rng = random.Random(args.seed)
    agent = SelfPlayClashAgent(weights_dict, rng)

    stats = {"white": 0, "black": 0, "draw": 0, "sim_sec": 0.0}
    replay_buffer: List[Tuple[List[Tuple[int, float]], int, float, float, float]] = []
    t_start = time.monotonic()
    last_loss = 0.0

    for game_idx in range(1, args.games + 1):
        winner, sim_sec, samples = simulate_headless_clash_game(
            agent,
            rng,
            decision_interval=args.decision_interval,
            sim_dt=args.sim_dt,
        )
        stats[winner] += 1
        stats["sim_sec"] += sim_sec
        replay_buffer.extend(samples)

        if game_idx % 16 == 0 or game_idx == args.games:
            if len(replay_buffer) > 8192:
                replay_buffer = replay_buffer[-8192:]
            last_loss = backend.train_ppo_batch(replay_buffer)
            weights_dict = backend.export_weights_dict(start_games + game_idx)
            agent = SelfPlayClashAgent(weights_dict, rng)

        if game_idx % args.checkpoint_every == 0 or game_idx == args.games:
            elapsed = time.monotonic() - t_start
            w_pct = 100.0 * stats["white"] / game_idx
            b_pct = 100.0 * stats["black"] / game_idx
            d_pct = 100.0 * stats["draw"] / game_idx
            avg_sim = stats["sim_sec"] / game_idx

            ckpt_json = ckpt_dir / f"clash_ckpt_{start_games + game_idx}.json"
            save_json_weights(weights_dict, ckpt_json)
            if HAS_TORCH:
                ckpt_pt = ckpt_dir / f"clash_ckpt_{start_games + game_idx}.pt"
                backend.save_pt(ckpt_pt, start_games + game_idx)

            print(
                f"[{game_idx}/{args.games}] W: {w_pct:.1f}% | B: {b_pct:.1f}% | "
                f"D: {d_pct:.1f}% | Avg sim: {avg_sim:.1f}s | Loss: {last_loss:.4f} | "
                f"Elapsed: {elapsed:.1f}s | Ckpt: {ckpt_json.name}",
                flush=True,
            )

    save_json_weights(weights_dict, output_path)
    size_mb = output_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Training complete. Exported JSON weights to {output_path} ({size_mb:.2f} MB)")

    if HAS_TORCH:
        backend.save_pt(pt_output_path, start_games + args.games)
        pt_mb = pt_output_path.stat().st_size / (1024.0 * 1024.0)
        print(f"Exported PyTorch weights to {pt_output_path} ({pt_mb:.2f} MB)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Clash Chess ~1200 Elo Self-Play Bot")
    parser.add_argument("--games", type=int, default=1000, help="Number of self-play games")
    parser.add_argument("--checkpoint-every", type=int, default=250, help="Games between checkpoints")
    parser.add_argument("--decision-interval", type=float, default=0.52, help="Simulated reaction interval (sec)")
    parser.add_argument("--sim-dt", type=float, default=0.05, help="Simulated tick step (sec)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Optimizer learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", type=str, default=str(DEFAULT_MODEL_PATH), help="JSON output path")
    parser.add_argument("--pt-output", type=str, default=str(DEFAULT_PT_PATH), help="PyTorch .pt output path")
    parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint path (.json or .pt)")
    parser.add_argument("--init-only", action="store_true", help="Only generate pre-calibrated weights")
    parser.add_argument("--precalibrate-only", action="store_true", help="Only generate pre-calibrated weights")
    return parser.parse_args()


if __name__ == "__main__":
    train_self_play(parse_args())
