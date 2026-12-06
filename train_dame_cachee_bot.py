"""Headless Self-Play training script for Dame Cachée (Hidden Queen) Amateur (~1200 Elo) bot.

Supports PyTorch (auto-detecting CUDA on Google Colab / Kaggle or CPU) with an
automatic NumPy fallback when PyTorch is not installed locally. Enforces strict
zero-cheat incomplete-information isolation during self-play via per-player
observed boards and OpponentHQBeliefTracker instances.

Exports compact (< 5 MB) frozen weights to models/dame_cachee_bot_1200.json
(and .pt when PyTorch is available).
"""

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dame_cachee_bot import (
    DEFAULT_MODEL_PATH,
    EARLY_REVEAL_PENALTY,
    EARLY_REVEAL_PLY_LIMIT,
    HIDDEN1_DIM,
    HIDDEN2_DIM,
    HIDDEN_QUEEN_SELF_VALUE,
    INPUT_DIM,
    PIECE_VALUES,
    OpponentHQBeliefTracker,
    apply_move_hq,
    choose_hidden_queen_pawn,
    create_precalibrated_model,
    encode_sparse_features,
    get_legal_moves_hq,
    heuristic_eval_observed,
    is_in_check_hq,
    is_square_attacked_hq,
    undo_move_hq,
)

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


def create_initial_hq_board() -> List[List[str]]:
    empty_row = [""] * 8
    return [
        ["r", "n", "b", "q", "k", "b", "n", "r"],
        ["p", "p", "p", "p", "p", "p", "p", "p"],
        empty_row[:],
        empty_row[:],
        empty_row[:],
        empty_row[:],
        ["P", "P", "P", "P", "P", "P", "P", "P"],
        ["R", "N", "B", "Q", "K", "B", "N", "R"],
    ]


def create_initial_castling_rights() -> dict:
    return {
        "white": {"kingside": 7, "queenside": 0},
        "black": {"kingside": 7, "queenside": 0},
    }


def mask_board_for_observer(
    true_board: List[List[str]],
    observer_color: str,
    hidden_queen: Dict[str, Optional[List[int]]],
    hq_revealed: Dict[str, bool],
) -> List[List[str]]:
    """Return a board copy hiding an unrevealed opponent Hidden Queen."""
    masked = [row[:] for row in true_board]
    opp = "black" if observer_color == "white" else "white"
    if hidden_queen.get(opp) and not hq_revealed.get(opp):
        hr, hc = hidden_queen[opp]
        if masked[hr][hc].lower() == "q":
            masked[hr][hc] = "P" if opp == "white" else "p"
    return masked


class FastHQSelfPlayAgent:
    """In-memory zero-cheat training agent for headless Dame Cachée self-play."""

    def __init__(self, weights_dict: dict, rng: random.Random):
        self.rng = rng
        self.w1 = weights_dict["w1"]
        self.b1 = weights_dict["b1"]
        self.w2 = weights_dict["w2"]
        self.b2 = weights_dict["b2"]
        self.w3 = weights_dict["w3"]
        self.b3 = float(weights_dict["b3"])
        self.nn_weight = float(weights_dict.get("nn_weight", 0.30))

    def nn_forward(
        self,
        observed_board: List[List[str]],
        turn: str,
        own_hq: Optional[List[int]],
        opp_belief_grid: List[List[float]],
        castling_rights: Optional[dict],
        own_hq_revealed: bool,
        opp_hq_revealed: bool,
    ) -> float:
        feats = encode_sparse_features(
            observed_board,
            turn,
            own_hq,
            opp_belief_grid,
            castling_rights,
            own_hq_revealed,
            opp_hq_revealed,
        )
        h1 = list(self.b1)
        for idx, val in feats:
            row = self.w1[idx]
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
        for i in range(HIDDEN1_DIM):
            act = h1[i]
            if act > 0.0:
                row2 = self.w2[i]
                for j in range(HIDDEN2_DIM):
                    h2[j] += act * row2[j]

        out = self.b3
        for j in range(HIDDEN2_DIM):
            act2 = h2[j]
            if act2 > 0.0:
                out += act2 * self.w3[j]
        return math.tanh(out)

    def evaluate_white(
        self,
        observed_board: List[List[str]],
        observer_color: str,
        turn: str,
        own_hq: Optional[List[int]],
        opp_belief_grid: List[List[float]],
        castling_rights: Optional[dict],
        own_hq_revealed: bool,
        opp_hq_revealed: bool,
    ) -> float:
        sign = 1.0 if observer_color == "white" else -1.0
        h_obs = heuristic_eval_observed(
            observed_board,
            observer_color,
            own_hq,
            opp_belief_grid,
            own_hq_revealed,
            opp_hq_revealed,
        )
        if abs(h_obs) > 500.0:
            return h_obs * sign
        nn_white = self.nn_forward(
            observed_board,
            turn,
            own_hq,
            opp_belief_grid,
            castling_rights,
            own_hq_revealed,
            opp_hq_revealed,
        )
        return (1.0 - self.nn_weight) * (h_obs * sign) + self.nn_weight * (nn_white * 8.0)

    def select_selfplay_move(
        self,
        observed_board: List[List[str]],
        turn: str,
        own_hq: Optional[List[int]],
        own_hq_revealed: bool,
        opp_hq_revealed: bool,
        opp_belief_grid: List[List[float]],
        castling_rights: dict,
        legal_moves: List[dict],
        temperature: float = 0.35,
        epsilon: float = 0.06,
        ply_count: int = 0,
    ) -> Tuple[dict, float]:
        """Fast 1-ply observed-state move selection for high-speed self-play."""
        if len(legal_moves) == 1:
            v = self.evaluate_white(
                observed_board,
                turn,
                turn,
                own_hq,
                opp_belief_grid,
                castling_rights,
                own_hq_revealed,
                opp_hq_revealed,
            )
            return legal_moves[0], v

        sign = 1.0 if turn == "white" else -1.0
        opp = "black" if turn == "white" else "white"

        work_board = [row[:] for row in observed_board]
        hq_work = {
            "white": list(own_hq) if (turn == "white" and own_hq) else None,
            "black": list(own_hq) if (turn == "black" and own_hq) else None,
        }
        rev_work = {turn: bool(own_hq_revealed), opp: bool(opp_hq_revealed)}
        cr_work = {c: dict(castling_rights[c]) for c in ("white", "black")}

        scored: List[Tuple[float, dict]] = []
        for m in legal_moves:
            _, undo = apply_move_hq(work_board, m, turn, hq_work, rev_work, cr_work, "Q")

            if undo["captured"].lower() == "k":
                undo_move_hq(work_board, undo, hq_work, rev_work, cr_work)
                return m, 1000.0 * sign

            val_white = self.evaluate_white(
                work_board,
                turn,
                opp,
                hq_work.get(turn),
                opp_belief_grid,
                cr_work,
                rev_work[turn],
                rev_work[opp],
            )
            val = val_white * sign

            tr, tc = m["to"]
            is_hq_piece = hq_work.get(turn) == [tr, tc] and not rev_work[turn]
            moved_val = HIDDEN_QUEEN_SELF_VALUE if is_hq_piece else PIECE_VALUES.get(work_board[tr][tc].lower(), 0.0)
            if moved_val >= 3.0 and is_square_attacked_hq(work_board, tr, tc, opp, None):
                if not is_square_attacked_hq(work_board, tr, tc, turn, hq_work.get(turn)):
                    val -= moved_val * 0.55

            if is_in_check_hq(work_board, opp, hq_work.get(turn)):
                val += 0.25

            if m.get("hq_reveal") and not own_hq_revealed and ply_count < EARLY_REVEAL_PLY_LIMIT:
                val -= EARLY_REVEAL_PENALTY

            undo_move_hq(work_board, undo, hq_work, rev_work, cr_work)
            scored.append((val, m))

        scored.sort(key=lambda x: x[0], reverse=True)
        best_val = scored[0][0]

        if self.rng.random() < epsilon:
            safe = [item for item in scored[:5] if (best_val - item[0]) <= 1.2]
            chosen = self.rng.choice(safe or scored[:1])
            return chosen[1], chosen[0] * sign

        top_pool = [item for item in scored[:4] if (best_val - item[0]) <= 0.60]
        if len(top_pool) <= 1 or temperature <= 0.01:
            return scored[0][1], best_val * sign

        inv_t = 1.0 / temperature
        ws = [math.exp((sc - best_val) * inv_t) for sc, _ in top_pool]
        tot = sum(ws)
        r = self.rng.random() * tot
        acc = 0.0
        for w, (sc, mv) in zip(ws, top_pool):
            acc += w
            if r <= acc:
                return mv, sc * sign
        return top_pool[0][1], top_pool[0][0] * sign


def _material_white_true(board: List[List[str]], hidden_queen: Dict[str, Optional[List[int]]], hq_revealed: Dict[str, bool]) -> float:
    score = 0.0
    for r in range(8):
        for c in range(8):
            p = board[r][c]
            if not p:
                continue
            if p.lower() == "k":
                continue
            if hidden_queen.get("white") == [r, c] and not hq_revealed.get("white"):
                val = HIDDEN_QUEEN_SELF_VALUE
            elif hidden_queen.get("black") == [r, c] and not hq_revealed.get("black"):
                val = HIDDEN_QUEEN_SELF_VALUE
            else:
                val = PIECE_VALUES.get(p.lower(), 0.0)
            score += val if p.isupper() else -val
    return score


def simulate_headless_game(
    agent: FastHQSelfPlayAgent,
    rng: random.Random,
    max_moves: int = 150,
    td_lambda: float = 0.7,
    gamma: float = 0.99,
) -> Tuple[str, int, List[Tuple[List[Tuple[int, float]], float]]]:
    """Play one full headless Dame Cachée game under official rules & zero-cheat isolation."""
    board = create_initial_hq_board()
    castling_rights = create_initial_castling_rights()
    hidden_queen: Dict[str, Optional[List[int]]] = {
        "white": choose_hidden_queen_pawn("white", rng),
        "black": choose_hidden_queen_pawn("black", rng),
    }
    hq_revealed: Dict[str, bool] = {"white": False, "black": False}

    trackers = {
        "white": OpponentHQBeliefTracker("white"),
        "black": OpponentHQBeliefTracker("black"),
    }

    turn = "white"
    ep_target: Optional[List[int]] = None
    trajectory: List[Tuple[List[Tuple[int, float]], float]] = []
    seen_hashes: Dict[str, int] = {}
    winner = "draw"
    plies = 0
    max_plies = max_moves * 2

    while plies < max_plies:
        legal = get_legal_moves_hq(board, turn, hidden_queen, ep_target, castling_rights)
        if not legal:
            opp = "black" if turn == "white" else "white"
            if is_in_check_hq(board, turn, hidden_queen.get(opp)):
                winner = opp
            else:
                winner = "draw"
            break

        opp = "black" if turn == "white" else "white"
        observed_board = mask_board_for_observer(board, turn, hidden_queen, hq_revealed)
        trackers[turn].sync_with_observed_board(observed_board, hq_revealed[opp])
        opp_belief_grid = trackers[turn].to_grid()

        feats = encode_sparse_features(
            observed_board,
            turn,
            hidden_queen.get(turn),
            opp_belief_grid,
            castling_rights,
            hq_revealed[turn],
            hq_revealed[opp],
        )

        mv, eval_white_est = agent.select_selfplay_move(
            observed_board,
            turn,
            hidden_queen.get(turn),
            hq_revealed[turn],
            hq_revealed[opp],
            opp_belief_grid,
            castling_rights,
            legal,
            ply_count=plies,
        )

        v_est = math.tanh(eval_white_est / 6.0)
        trajectory.append((feats, v_est))

        sr, sc = mv["from"]
        tr, tc = mv["to"]
        moving_before = board[sr][sc]
        was_opp_hq_before = hidden_queen.get(opp) == ([sr, tc] if mv.get("is_ep") else [tr, tc])
        ep_target, undo = apply_move_hq(board, mv, turn, hidden_queen, hq_revealed, castling_rights, "Q")
        plies += 1

        # Update opponent's belief tracker strictly from publicly visible move outcomes
        is_promo = (not mv.get("is_castling")) and moving_before.lower() == "p" and (tr == 0 or tr == 7) and not mv.get("hq_reveal")
        if undo["captured"] or mv.get("is_ep"):
            cap_r, cap_c = (sr, tc) if mv.get("is_ep") else (tr, tc)
            # Active mover captured opponent's piece; opp's own tracker doesn't track own HQ,
            # while active mover's tracker removes captured enemy pawn if applicable.
            trackers[turn].on_capture_at(cap_r, cap_c, was_opp_hq_revealed=hq_revealed[opp] and was_opp_hq_before)
        if not mv.get("is_castling"):
            trackers[opp].on_opponent_move(
                sr,
                sc,
                tr,
                tc,
                revealed_flag=bool(mv.get("hq_reveal")),
                is_promotion=is_promo,
                is_capture=bool(undo["captured"] or mv.get("is_ep")),
            )

        if undo["captured"].lower() == "k":
            winner = turn
            break

        # Threefold repetition anti-loop guard
        pos_key = "".join(p or "." for row in board for p in row) + turn[0] + (
            f"{hidden_queen['white']}{hidden_queen['black']}{hq_revealed['white']}{hq_revealed['black']}"
        )
        cnt = seen_hashes.get(pos_key, 0) + 1
        seen_hashes[pos_key] = cnt
        if cnt >= 3:
            winner = "draw"
            break

        turn = opp
    else:
        mat_final = _material_white_true(board, hidden_queen, hq_revealed)
        if mat_final >= 2.5:
            winner = "white"
        elif mat_final <= -2.5:
            winner = "black"
        else:
            winner = "draw"

    if winner == "white":
        z = 1.0
    elif winner == "black":
        z = -1.0
    else:
        z = math.tanh(_material_white_true(board, hidden_queen, hq_revealed) / 10.0) * 0.25

    samples: List[Tuple[List[Tuple[int, float]], float]] = []
    n_steps = len(trajectory)
    if n_steps > 0:
        g_next = z
        for t in range(n_steps - 1, -1, -1):
            feats_t, v_t = trajectory[t]
            target_t = (1.0 - td_lambda) * v_t + td_lambda * (gamma * g_next)
            target_t = 0.65 * target_t + 0.35 * z
            target_t = max(-1.0, min(1.0, target_t))
            samples.append((feats_t, target_t))
            g_next = target_t
        samples.reverse()

    return winner, (plies + 1) // 2, samples


if HAS_TORCH:
    class DameCacheeValueNet(nn.Module):
        """Lightweight PyTorch MLP (907 -> 64 -> 32 -> 1) matching inference JSON."""

        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(INPUT_DIM, HIDDEN1_DIM)
            self.fc2 = nn.Linear(HIDDEN1_DIM, HIDDEN2_DIM)
            self.fc3 = nn.Linear(HIDDEN2_DIM, 1)

        def forward(self, x):
            h1 = torch.relu(self.fc1(x))
            h2 = torch.relu(self.fc2(h1))
            return torch.tanh(self.fc3(h2)).squeeze(-1)


class TorchBackend:
    """PyTorch GPU/CPU training backend for Colab, Kaggle, or CUDA workstations."""

    def __init__(self, weights_dict: dict, lr: float):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = DameCacheeValueNet().to(self.device)
        self.load_from_dict(weights_dict)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        self.criterion = nn.MSELoss()

    def load_from_dict(self, data: dict) -> None:
        with torch.no_grad():
            w1 = torch.tensor(data["w1"], dtype=torch.float32)
            b1 = torch.tensor(data["b1"], dtype=torch.float32)
            w2 = torch.tensor(data["w2"], dtype=torch.float32)
            b2 = torch.tensor(data["b2"], dtype=torch.float32)
            w3 = torch.tensor(data["w3"], dtype=torch.float32).unsqueeze(0)
            b3 = torch.tensor([float(data["b3"])], dtype=torch.float32)
            self.model.fc1.weight.copy_(w1.t())
            self.model.fc1.bias.copy_(b1)
            self.model.fc2.weight.copy_(w2.t())
            self.model.fc2.bias.copy_(b2)
            self.model.fc3.weight.copy_(w3)
            self.model.fc3.bias.copy_(b3)

    def train_batch(self, samples: List[Tuple[List[Tuple[int, float]], float]], batch_size: int = 256) -> float:
        if not samples:
            return 0.0
        self.model.train()
        n = len(samples)
        x_dense = torch.zeros((n, INPUT_DIM), dtype=torch.float32)
        y_vals = torch.empty((n,), dtype=torch.float32)
        for i, (feats, target) in enumerate(samples):
            for idx, val in feats:
                x_dense[i, idx] = val
            y_vals[i] = target

        x_dense = x_dense.to(self.device)
        y_vals = y_vals.to(self.device)

        perm = torch.randperm(n, device=self.device)
        total_loss = 0.0
        steps = 0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            self.optimizer.zero_grad()
            preds = self.model(x_dense[idx])
            loss = self.criterion(preds, y_vals[idx])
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
            w3 = self.model.fc3.weight.detach().cpu().squeeze(0).tolist()
            b3 = float(self.model.fc3.bias.detach().cpu().item())

        return _package_weights_dict(w1, b1, w2, b2, w3, b3, games_trained)

    def save_pt(self, pt_path: Path, games_trained: int) -> None:
        pt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "games_trained": games_trained,
                "architecture": [INPUT_DIM, HIDDEN1_DIM, HIDDEN2_DIM, 1],
            },
            pt_path,
        )


class NumpyBackend:
    """Pure NumPy fallback MLP trainer for local CPU environments without PyTorch."""

    def __init__(self, weights_dict: dict, lr: float):
        self.device = "cpu (numpy)"
        self.lr = lr
        self.w1 = np.array(weights_dict["w1"], dtype=np.float32)
        self.b1 = np.array(weights_dict["b1"], dtype=np.float32)
        self.w2 = np.array(weights_dict["w2"], dtype=np.float32)
        self.b2 = np.array(weights_dict["b2"], dtype=np.float32)
        self.w3 = np.array(weights_dict["w3"], dtype=np.float32).reshape(HIDDEN2_DIM, 1)
        self.b3 = np.array([float(weights_dict["b3"])], dtype=np.float32)

        self.t = 0
        self.params = [self.w1, self.b1, self.w2, self.b2, self.w3, self.b3]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]

    def train_batch(self, samples: List[Tuple[List[Tuple[int, float]], float]], batch_size: int = 256) -> float:
        if not samples:
            return 0.0
        n = len(samples)
        x_all = np.zeros((n, INPUT_DIM), dtype=np.float32)
        y_all = np.zeros((n, 1), dtype=np.float32)
        for i, (feats, target) in enumerate(samples):
            for idx, val in feats:
                x_all[i, idx] = val
            y_all[i, 0] = target

        perm = np.random.permutation(n)
        total_loss = 0.0
        steps = 0
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb = x_all[idx]
            yb = y_all[idx]
            bs = float(xb.shape[0])

            z1 = xb @ self.w1 + self.b1
            h1 = np.maximum(0.0, z1)
            z2 = h1 @ self.w2 + self.b2
            h2 = np.maximum(0.0, z2)
            z3 = h2 @ self.w3 + self.b3
            pred = np.tanh(z3)

            diff = pred - yb
            loss = float(np.mean(diff ** 2))
            total_loss += loss
            steps += 1

            dz3 = (2.0 / bs) * diff * (1.0 - pred ** 2)
            gw3 = h2.T @ dz3
            gb3 = np.sum(dz3, axis=0)

            dh2 = dz3 @ self.w3.T
            dz2 = dh2 * (z2 > 0.0)
            gw2 = h1.T @ dz2
            gb2 = np.sum(dz2, axis=0)

            dh1 = dz2 @ self.w2.T
            dz1 = dh1 * (z1 > 0.0)
            gw1 = xb.T @ dz1
            gb1 = np.sum(dz1, axis=0)

            grads = [gw1, gb1, gw2, gb2, gw3, gb3]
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
            self.w3.reshape(-1).tolist(),
            float(self.b3[0]),
            games_trained,
        )


def _round_matrix(mat, decimals: int = 4):
    return [[round(float(v), decimals) for v in row] for row in mat]


def _round_vector(vec, decimals: int = 4):
    return [round(float(v), decimals) for v in vec]


def _package_weights_dict(w1, b1, w2, b2, w3, b3, games_trained: int) -> dict:
    nn_weight = round(min(0.35, 0.25 + 0.10 * min(1.0, games_trained / 1000.0)), 3)
    return {
        "format": "dame_cachee_mlp_v1",
        "elo_target": 1200,
        "architecture": [INPUT_DIM, HIDDEN1_DIM, HIDDEN2_DIM, 1],
        "nn_weight": nn_weight,
        "temperature": 0.28,
        "blunder_margin": 0.45,
        "games_trained": int(games_trained),
        "w1": _round_matrix(w1, 4),
        "b1": _round_vector(b1, 4),
        "w2": _round_matrix(w2, 4),
        "b2": _round_vector(b2, 4),
        "w3": _round_vector(w3, 4),
        "b3": round(float(b3), 4),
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
                json.loads(create_precalibrated_model(target_output).read_text(encoding="utf-8"))
                if not target_output.exists()
                else json.loads(target_output.read_text(encoding="utf-8"))
            )
            tb = TorchBackend(base, lr=1e-3)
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
        backend = TorchBackend(weights_dict, lr=args.lr)
        device_label = f"PyTorch ({backend.device})"
    elif HAS_NUMPY:
        backend = NumpyBackend(weights_dict, lr=args.lr)
        device_label = "NumPy (cpu)"
    else:
        raise RuntimeError("PyTorch or NumPy is required to run self-play training.")

    print(
        f"Starting Dame Cachée Self-Play training | Backend: {device_label} | "
        f"Target games: {args.games} | Max moves/game: {args.max_moves} | "
        f"Checkpoint every: {args.checkpoint_every}"
    )

    rng = random.Random(args.seed)
    agent = FastHQSelfPlayAgent(weights_dict, rng)

    stats = {"white": 0, "black": 0, "draw": 0, "moves": 0}
    replay_buffer: List[Tuple[List[Tuple[int, float]], float]] = []
    t_start = time.monotonic()
    last_loss = 0.0

    for game_idx in range(1, args.games + 1):
        winner, moves_cnt, samples = simulate_headless_game(
            agent, rng, max_moves=args.max_moves
        )
        stats[winner] += 1
        stats["moves"] += moves_cnt
        replay_buffer.extend(samples)

        if game_idx % 16 == 0 or game_idx == args.games:
            if len(replay_buffer) > 8192:
                replay_buffer = replay_buffer[-8192:]
            last_loss = backend.train_batch(replay_buffer)
            weights_dict = backend.export_weights_dict(start_games + game_idx)
            agent = FastHQSelfPlayAgent(weights_dict, rng)

        if game_idx % args.checkpoint_every == 0 or game_idx == args.games:
            elapsed = time.monotonic() - t_start
            w_pct = 100.0 * stats["white"] / game_idx
            b_pct = 100.0 * stats["black"] / game_idx
            d_pct = 100.0 * stats["draw"] / game_idx
            avg_m = stats["moves"] / game_idx

            ckpt_json = ckpt_dir / f"dame_cachee_ckpt_{start_games + game_idx}.json"
            save_json_weights(weights_dict, ckpt_json)
            if HAS_TORCH:
                ckpt_pt = ckpt_dir / f"dame_cachee_ckpt_{start_games + game_idx}.pt"
                backend.save_pt(ckpt_pt, start_games + game_idx)

            print(
                f"[{game_idx}/{args.games}] W: {w_pct:.1f}% | B: {b_pct:.1f}% | "
                f"D: {d_pct:.1f}% | Avg moves: {avg_m:.1f} | Loss: {last_loss:.4f} | "
                f"Elapsed: {elapsed:.1f}s | Ckpt: {ckpt_json.name}"
            )

    save_json_weights(weights_dict, output_path)
    size_mb = output_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Training complete. Exported JSON weights to {output_path} ({size_mb:.2f} MB)")

    if HAS_TORCH:
        backend.save_pt(pt_output_path, start_games + args.games)
        pt_mb = pt_output_path.stat().st_size / (1024.0 * 1024.0)
        print(f"Exported PyTorch weights to {pt_output_path} ({pt_mb:.2f} MB)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Dame Cachée ~1200 Elo Self-Play Bot")
    parser.add_argument("--games", type=int, default=2000, help="Number of self-play games")
    parser.add_argument("--max-moves", type=int, default=150, help="Move cap per game (anti-loop)")
    parser.add_argument("--checkpoint-every", type=int, default=500, help="Games between checkpoints")
    parser.add_argument("--lr", type=float, default=1e-3, help="Optimizer learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", type=str, default=str(DEFAULT_MODEL_PATH), help="JSON output path")
    parser.add_argument("--pt-output", type=str, default="models/dame_cachee_bot_1200.pt", help="PyTorch .pt output path")
    parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint path (.json or .pt)")
    parser.add_argument("--init-only", action="store_true", help="Only generate pre-calibrated weights")
    parser.add_argument("--precalibrate-only", action="store_true", help="Only generate pre-calibrated weights")
    return parser.parse_args()


if __name__ == "__main__":
    train_self_play(parse_args())
