"""Headless Self-Play training script for Dame Cachée Grand Master (~2500–2700 Elo).

Ready for Kaggle Notebooks, Google Colab, and local CPU testing (auto-detects CUDA / CPU).
Strict zero-cheat incomplete-information isolation during self-play:
- Each side observes only its own masked board and its own Hidden Queen pawn.
- Each side tracks enemy Hidden Queen probabilities via GMOpponentHQBeliefTracker.
- Host pawns are randomly rotated across all 8 files (including wings) with anti-repetition
  so the network learns equally well with central and flank Hidden Queens.
- Residual Policy-Value MLP (1035 -> 256 -> 256(res) -> 128 -> 64 -> Value(1) + Policy(128))
  exported strictly < 25 MB to models/dame_cachee_bot_2600.json (and .pt under PyTorch).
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

from dame_cachee_bot import (
    PIECE_VALUES,
    apply_move_hq,
    get_legal_moves_hq,
    is_in_check_hq,
    is_square_attacked_hq,
    undo_move_hq,
)
from dame_cachee_bot_gm import (
    GM_EARLY_REVEAL_PENALTY,
    GM_EARLY_REVEAL_PLY_LIMIT,
    GM_H1,
    GM_H2,
    GM_H3,
    GM_H4,
    GM_INPUT_DIM,
    GM_MODEL_PATH,
    GM_MODEL_PT_PATH,
    GM_OWN_HQ_VALUE,
    GM_POLICY_DIM,
    GMOpponentHQBeliefTracker,
    _build_precalibrated_gm_weights,
    choose_gm_hidden_queen_pawn,
    create_precalibrated_gm_model,
    encode_gm_sparse_features,
    gm_heuristic_eval_observed,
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
MAX_EXPORT_BYTES = 25 * 1024 * 1024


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
    masked = [row[:] for row in true_board]
    opp = "black" if observer_color == "white" else "white"
    if hidden_queen.get(opp) and not hq_revealed.get(opp):
        hr, hc = hidden_queen[opp]
        if masked[hr][hc].lower() == "q":
            masked[hr][hc] = "P" if opp == "white" else "p"
    return masked


def _true_material_white(
    board: List[List[str]],
    hidden_queen: Dict[str, Optional[List[int]]],
    hq_revealed: Dict[str, bool],
) -> float:
    score = 0.0
    for r in range(8):
        for c in range(8):
            p = board[r][c]
            if not p or p.lower() == "k":
                continue
            if hidden_queen.get("white") == [r, c] and not hq_revealed.get("white"):
                val = GM_OWN_HQ_VALUE
            elif hidden_queen.get("black") == [r, c] and not hq_revealed.get("black"):
                val = GM_OWN_HQ_VALUE
            else:
                val = PIECE_VALUES.get(p.lower(), 0.0)
            score += val if p.isupper() else -val
    return score


if HAS_TORCH:
    class DameCacheeGMNet(nn.Module):
        """Compact Residual Policy-Value MLP for Dame Cachée Grand Master."""

        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(GM_INPUT_DIM, GM_H1)
            self.fc2 = nn.Linear(GM_H1, GM_H2)
            self.fc3 = nn.Linear(GM_H2, GM_H3)
            self.fc4 = nn.Linear(GM_H3, GM_H4)
            self.value_head = nn.Linear(GM_H4, 1)
            self.policy_head = nn.Linear(GM_H4, GM_POLICY_DIM)

        def forward(self, x):
            h1 = F.relu(self.fc1(x))
            h2 = F.relu(h1 + self.fc2(h1))  # residual connection
            h3 = F.relu(self.fc3(h2))
            h4 = F.relu(self.fc4(h3))
            val = torch.tanh(self.value_head(h4)).squeeze(-1)
            pol = self.policy_head(h4)
            return val, pol


def export_gm_json_from_dict(weights_dict: dict, out_path: Path, games_trained: int) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "dame_cachee_gm_res_pv_v1",
        "elo_target": 2600,
        "architecture": [GM_INPUT_DIM, GM_H1, GM_H2, GM_H3, GM_H4, 1, GM_POLICY_DIM],
        "nn_weight": float(weights_dict.get("nn_weight", 0.36)),
        "games_trained": int(games_trained),
        "w1": weights_dict["w1"],
        "b1": weights_dict["b1"],
        "w2": weights_dict["w2"],
        "b2": weights_dict["b2"],
        "w3": weights_dict["w3"],
        "b3": weights_dict["b3"],
        "w4": weights_dict["w4"],
        "b4": weights_dict["b4"],
        "w_v": weights_dict["w_v"],
        "b_v": float(weights_dict["b_v"]),
        "w_p": weights_dict["w_p"],
        "b_p": weights_dict["b_p"],
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    size = out_path.stat().st_size
    if size >= MAX_EXPORT_BYTES:
        raise RuntimeError(f"Exported model {out_path} exceeds 25 MB limit ({size} bytes)")
    return out_path


def _torch_to_weights_dict(model, nn_weight: float = 0.36) -> dict:
    with torch.no_grad():
        return {
            "nn_weight": nn_weight,
            "w1": [[round(float(v), 4) for v in row] for row in model.fc1.weight.t().cpu().tolist()],
            "b1": [round(float(v), 4) for v in model.fc1.bias.cpu().tolist()],
            "w2": [[round(float(v), 4) for v in row] for row in model.fc2.weight.t().cpu().tolist()],
            "b2": [round(float(v), 4) for v in model.fc2.bias.cpu().tolist()],
            "w3": [[round(float(v), 4) for v in row] for row in model.fc3.weight.t().cpu().tolist()],
            "b3": [round(float(v), 4) for v in model.fc3.bias.cpu().tolist()],
            "w4": [[round(float(v), 4) for v in row] for row in model.fc4.weight.t().cpu().tolist()],
            "b4": [round(float(v), 4) for v in model.fc4.bias.cpu().tolist()],
            "w_v": [round(float(v), 4) for v in model.value_head.weight.squeeze(0).cpu().tolist()],
            "b_v": round(float(model.value_head.bias.item()), 4),
            "w_p": [[round(float(v), 4) for v in row] for row in model.policy_head.weight.t().cpu().tolist()],
            "b_p": [round(float(v), 4) for v in model.policy_head.bias.cpu().tolist()],
        }


def _load_weights_dict_into_torch(model, weights_dict: dict) -> None:
    with torch.no_grad():
        model.fc1.weight.copy_(torch.tensor(weights_dict["w1"], dtype=torch.float32).t())
        model.fc1.bias.copy_(torch.tensor(weights_dict["b1"], dtype=torch.float32))
        model.fc2.weight.copy_(torch.tensor(weights_dict["w2"], dtype=torch.float32).t())
        model.fc2.bias.copy_(torch.tensor(weights_dict["b2"], dtype=torch.float32))
        model.fc3.weight.copy_(torch.tensor(weights_dict["w3"], dtype=torch.float32).t())
        model.fc3.bias.copy_(torch.tensor(weights_dict["b3"], dtype=torch.float32))
        model.fc4.weight.copy_(torch.tensor(weights_dict["w4"], dtype=torch.float32).t())
        model.fc4.bias.copy_(torch.tensor(weights_dict["b4"], dtype=torch.float32))
        model.value_head.weight.copy_(torch.tensor([weights_dict["w_v"]], dtype=torch.float32))
        model.value_head.bias.copy_(torch.tensor([float(weights_dict["b_v"])], dtype=torch.float32))
        model.policy_head.weight.copy_(torch.tensor(weights_dict["w_p"], dtype=torch.float32).t())
        model.policy_head.bias.copy_(torch.tensor(weights_dict["b_p"], dtype=torch.float32))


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


class FastGMSelfPlayAgent:
    """Fast zero-cheat Residual Policy-Value agent for headless GM self-play."""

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
        self.w4 = weights_dict["w4"]
        self.b4 = weights_dict["b4"]
        self.w_v = weights_dict["w_v"]
        self.b_v = float(weights_dict["b_v"])
        self.w_p = weights_dict["w_p"]
        self.b_p = weights_dict["b_p"]
        self.nn_weight = float(weights_dict.get("nn_weight", 0.36))

    def nn_forward(
        self,
        observed_board: List[List[str]],
        turn: str,
        own_hq: Optional[List[int]],
        opp_belief_grid: List[List[float]],
        castling_rights: Optional[dict],
        own_hq_revealed: bool,
        opp_hq_revealed: bool,
        recent_moves: Optional[List[Tuple[int, int, int, int]]],
    ) -> Tuple[float, List[float]]:
        feats = encode_gm_sparse_features(
            observed_board,
            turn,
            own_hq,
            opp_belief_grid,
            castling_rights,
            own_hq_revealed,
            opp_hq_revealed,
            recent_moves,
        )
        h1 = list(self.b1)
        for idx, val in feats:
            row = self.w1[idx]
            if val == 1.0:
                for j in range(GM_H1):
                    h1[j] += row[j]
            else:
                for j in range(GM_H1):
                    h1[j] += row[j] * val
        for j in range(GM_H1):
            if h1[j] < 0.0:
                h1[j] = 0.0

        h2 = [self.b2[j] + h1[j] for j in range(GM_H2)]
        for i in range(GM_H1):
            act = h1[i]
            if act > 0.0:
                row2 = self.w2[i]
                for j in range(GM_H2):
                    h2[j] += act * row2[j]
        for j in range(GM_H2):
            if h2[j] < 0.0:
                h2[j] = 0.0

        h3 = list(self.b3)
        for i in range(GM_H2):
            act = h2[i]
            if act > 0.0:
                row3 = self.w3[i]
                for j in range(GM_H3):
                    h3[j] += act * row3[j]
        for j in range(GM_H3):
            if h3[j] < 0.0:
                h3[j] = 0.0

        h4 = list(self.b4)
        for i in range(GM_H3):
            act = h3[i]
            if act > 0.0:
                row4 = self.w4[i]
                for j in range(GM_H4):
                    h4[j] += act * row4[j]
        for j in range(GM_H4):
            if h4[j] < 0.0:
                h4[j] = 0.0

        v_out = self.b_v
        p_out = list(self.b_p)
        for i in range(GM_H4):
            act = h4[i]
            if act > 0.0:
                v_out += act * self.w_v[i]
                rowp = self.w_p[i]
                for j in range(GM_POLICY_DIM):
                    p_out[j] += act * rowp[j]
        return math.tanh(v_out), p_out

    def select_move(
        self,
        observed_board: List[List[str]],
        turn: str,
        own_hq: Optional[List[int]],
        own_hq_revealed: bool,
        opp_hq_revealed: bool,
        opp_belief_grid: List[List[float]],
        castling_rights: dict,
        legal_moves: List[dict],
        recent_moves: Optional[List[Tuple[int, int, int, int]]],
        ply_count: int,
        temperature: float = 0.22,
        epsilon: float = 0.035,
    ) -> Tuple[dict, float]:
        sign = 1.0 if turn == "white" else -1.0
        opp = "black" if turn == "white" else "white"

        nn_v_white, policy = self.nn_forward(
            observed_board,
            turn,
            own_hq,
            opp_belief_grid,
            castling_rights,
            own_hq_revealed,
            opp_hq_revealed,
            recent_moves,
        )
        base_heur = gm_heuristic_eval_observed(
            observed_board, turn, own_hq, opp_belief_grid, own_hq_revealed, opp_hq_revealed
        )
        base_val = (1.0 - self.nn_weight) * base_heur + self.nn_weight * (nn_v_white * 9.0 * sign)

        if len(legal_moves) == 1:
            return legal_moves[0], base_val * sign

        work_board = [row[:] for row in observed_board]
        hq_work: Dict[str, Optional[List[int]]] = {
            "white": list(own_hq) if (turn == "white" and own_hq) else None,
            "black": list(own_hq) if (turn == "black" and own_hq) else None,
        }
        rev_work = {turn: bool(own_hq_revealed), opp: bool(opp_hq_revealed)}
        cr_work = {c: dict(castling_rights[c]) for c in ("white", "black")}
        has_non_reveal = any(not m.get("hq_reveal") for m in legal_moves)
        in_check = is_in_check_hq(work_board, turn, None)

        scored: List[Tuple[float, dict]] = []
        for m in legal_moves:
            sr, sc = m["from"]
            tr, tc = m["to"]
            cap_char = work_board[tr][tc]
            cap_val = PIECE_VALUES.get(cap_char.lower(), 0.0) if cap_char else (1.0 if m.get("is_ep") else 0.0)
            _, undo = apply_move_hq(work_board, m, turn, hq_work, rev_work, cr_work, "Q")

            if undo["captured"].lower() == "k":
                undo_move_hq(work_board, undo, hq_work, rev_work, cr_work)
                return m, 1000.0 * sign

            h_after = gm_heuristic_eval_observed(
                work_board, turn, hq_work.get(turn), opp_belief_grid, rev_work[turn], rev_work[opp]
            )
            score = h_after + (policy[sr * 8 + sc] + policy[64 + tr * 8 + tc]) * 0.14

            is_hq_piece = hq_work.get(turn) == [tr, tc] and not rev_work[turn]
            moved_val = GM_OWN_HQ_VALUE if is_hq_piece else PIECE_VALUES.get(work_board[tr][tc].lower(), 0.0)
            if moved_val >= 3.0 and is_square_attacked_hq(work_board, tr, tc, opp, None):
                if not is_square_attacked_hq(work_board, tr, tc, turn, hq_work.get(turn)):
                    score -= moved_val * 0.62

            gives_check = is_in_check_hq(work_board, opp, hq_work.get(turn))
            if gives_check:
                score += 0.30

            if m.get("hq_reveal") and not own_hq_revealed and ply_count < GM_EARLY_REVEAL_PLY_LIMIT:
                if not (in_check and not has_non_reveal) and cap_val < 2.5 and (score - base_heur) < 2.5:
                    score -= GM_EARLY_REVEAL_PENALTY

            undo_move_hq(work_board, undo, hq_work, rev_work, cr_work)
            scored.append((score, m))

        scored.sort(key=lambda item: item[0], reverse=True)
        best_score = scored[0][0]

        if self.rng.random() < epsilon:
            pool = [item for item in scored[:5] if (best_score - item[0]) <= 0.8]
            pick = self.rng.choice(pool or scored[:1])
            return pick[1], pick[0] * sign

        top_pool = [item for item in scored[:4] if (best_score - item[0]) <= 0.40]
        if len(top_pool) <= 1 or temperature <= 0.01:
            return scored[0][1], best_score * sign

        inv_t = 1.0 / temperature
        ws = [math.exp((sc - best_score) * inv_t) for sc, _ in top_pool]
        tot = sum(ws)
        r = self.rng.random() * tot
        acc = 0.0
        for w, (sc, mv) in zip(ws, top_pool):
            acc += w
            if r <= acc:
                return mv, sc * sign
        return top_pool[0][1], top_pool[0][0] * sign


def simulate_gm_headless_game(
    agent: FastGMSelfPlayAgent,
    rng: random.Random,
    max_moves: int = 180,
    td_lambda: float = 0.74,
    gamma: float = 0.99,
    recent_w_cols: Optional[deque] = None,
    recent_b_cols: Optional[deque] = None,
) -> Tuple[str, int, List[Tuple[List[Tuple[int, float]], float, int, int]]]:
    """Simulate one full zero-cheat GM Dame Cachée game returning (winner, plies, samples)."""
    board = create_initial_hq_board()
    castling_rights = create_initial_castling_rights()
    w_hq = choose_gm_hidden_queen_pawn("white", recent_cols=recent_w_cols, rng=rng)
    b_hq = choose_gm_hidden_queen_pawn("black", recent_cols=recent_b_cols, rng=rng)
    if recent_w_cols is not None:
        recent_w_cols.append(w_hq[1])
    if recent_b_cols is not None:
        recent_b_cols.append(b_hq[1])

    hidden_queen: Dict[str, Optional[List[int]]] = {"white": w_hq, "black": b_hq}
    hq_revealed: Dict[str, bool] = {"white": False, "black": False}
    trackers = {
        "white": GMOpponentHQBeliefTracker("white"),
        "black": GMOpponentHQBeliefTracker("black"),
    }

    turn = "white"
    ep_target: Optional[List[int]] = None
    trajectory: List[Tuple[List[Tuple[int, float]], float, int, int]] = []
    seen_hashes: Dict[str, int] = {}
    winner = "draw"
    plies = 0
    max_plies = max_moves * 2

    while plies < max_plies:
        legal = get_legal_moves_hq(board, turn, hidden_queen, ep_target, castling_rights)
        opp = "black" if turn == "white" else "white"
        if not legal:
            if is_in_check_hq(board, turn, hidden_queen.get(opp)):
                winner = opp
            else:
                winner = "draw"
            break

        observed_board = mask_board_for_observer(board, turn, hidden_queen, hq_revealed)
        trackers[turn].sync_with_observed_board(observed_board, hq_revealed[opp])
        opp_belief_grid = trackers[turn].to_grid()
        recent_list = list(trackers[turn].recent_moves)

        feats = encode_gm_sparse_features(
            observed_board,
            turn,
            hidden_queen.get(turn),
            opp_belief_grid,
            castling_rights,
            hq_revealed[turn],
            hq_revealed[opp],
            recent_list,
        )

        mv, eval_white_est = agent.select_move(
            observed_board,
            turn,
            hidden_queen.get(turn),
            hq_revealed[turn],
            hq_revealed[opp],
            opp_belief_grid,
            castling_rights,
            legal,
            recent_list,
            ply_count=plies,
        )

        sr, sc = mv["from"]
        tr, tc = mv["to"]
        from_sq = sr * 8 + sc
        to_sq = tr * 8 + tc
        v_est = math.tanh(eval_white_est / 7.5)
        trajectory.append((feats, v_est, from_sq, to_sq))

        moving_before = board[sr][sc]
        was_opp_hq_before = hidden_queen.get(opp) == ([sr, tc] if mv.get("is_ep") else [tr, tc])
        ep_target, undo = apply_move_hq(board, mv, turn, hidden_queen, hq_revealed, castling_rights, "Q")
        plies += 1

        is_promo = (
            (not mv.get("is_castling"))
            and moving_before.lower() == "p"
            and (tr == 0 or tr == 7)
            and not mv.get("hq_reveal")
        )
        if undo["captured"] or mv.get("is_ep"):
            cap_r, cap_c = (sr, tc) if mv.get("is_ep") else (tr, tc)
            trackers[turn].on_capture_at(
                cap_r, cap_c, was_opp_hq_revealed=hq_revealed[opp] and was_opp_hq_before
            )
        if not mv.get("is_castling"):
            opp_observed = mask_board_for_observer(board, opp, hidden_queen, hq_revealed)
            trackers[opp].on_opponent_move(
                sr,
                sc,
                tr,
                tc,
                revealed_flag=bool(mv.get("hq_reveal")),
                is_promotion=is_promo,
                is_capture=bool(undo["captured"] or mv.get("is_ep")),
                board_after=opp_observed,
                ply_count=plies,
            )

        if undo["captured"].lower() == "k":
            winner = turn
            break

        pos_key = f"{''.join(''.join(r) for r in board)}|{turn}|{hq_revealed['white']}|{hq_revealed['black']}"
        seen_hashes[pos_key] = seen_hashes.get(pos_key, 0) + 1
        if seen_hashes[pos_key] >= 3:
            winner = "draw"
            break

        turn = opp

    if plies >= max_plies and winner == "draw":
        mat = _true_material_white(board, hidden_queen, hq_revealed)
        if mat >= 3.5:
            winner = "white"
        elif mat <= -3.5:
            winner = "black"

    z_final = 1.0 if winner == "white" else (-1.0 if winner == "black" else 0.0)
    samples: List[Tuple[List[Tuple[int, float]], float, int, int]] = []
    running_g = z_final
    for feats, v_est, from_sq, to_sq in reversed(trajectory):
        running_g = td_lambda * z_final + (1.0 - td_lambda) * (gamma * running_g * 0.5 + 0.5 * v_est)
        running_g = max(-1.0, min(1.0, running_g))
        samples.append((feats, running_g, from_sq, to_sq))
    samples.reverse()
    return winner, plies, samples


def _update_sparse_python_gm(
    weights_dict: dict,
    samples: List[Tuple[List[Tuple[int, float]], float, int, int]],
    lr: float = 0.002,
) -> float:
    if not samples:
        return 0.0
    total_loss = 0.0
    w1, b1 = weights_dict["w1"], weights_dict["b1"]
    w2, b2 = weights_dict["w2"], weights_dict["b2"]
    w3, b3 = weights_dict["w3"], weights_dict["b3"]
    w4, b4 = weights_dict["w4"], weights_dict["b4"]
    w_v = weights_dict["w_v"]
    step = lr / max(1, len(samples))

    for feats, target, _, _ in samples:
        h1 = list(b1)
        for idx, val in feats:
            row = w1[idx]
            for j in range(GM_H1):
                h1[j] += row[j] * val
        h1 = [x if x > 0.0 else 0.0 for x in h1]

        h2 = [b2[j] + h1[j] for j in range(GM_H2)]
        for i in range(GM_H1):
            a = h1[i]
            if a > 0.0:
                row2 = w2[i]
                for j in range(GM_H2):
                    h2[j] += a * row2[j]
        h2 = [x if x > 0.0 else 0.0 for x in h2]

        h3 = list(b3)
        for i in range(GM_H2):
            a = h2[i]
            if a > 0.0:
                row3 = w3[i]
                for j in range(GM_H3):
                    h3[j] += a * row3[j]
        h3 = [x if x > 0.0 else 0.0 for x in h3]

        h4 = list(b4)
        for i in range(GM_H3):
            a = h3[i]
            if a > 0.0:
                row4 = w4[i]
                for j in range(GM_H4):
                    h4[j] += a * row4[j]
        h4 = [x if x > 0.0 else 0.0 for x in h4]

        raw = float(weights_dict["b_v"])
        for i in range(GM_H4):
            raw += h4[i] * w_v[i]
        pred = math.tanh(raw)
        err = pred - target
        total_loss += err * err
        d_raw = 2.0 * err * (1.0 - pred * pred) * step
        weights_dict["b_v"] = max(-2.0, min(2.0, float(weights_dict["b_v"]) - d_raw))
        for i in range(GM_H4):
            if h4[i] > 0.0:
                w_v[i] = max(-2.0, min(2.0, w_v[i] - d_raw * h4[i]))
    return total_loss / len(samples)


def train(
    games: int = 8000,
    checkpoint_every: int = 500,
    max_moves: int = 180,
    lr: float = 8e-4,
    batch_size: int = 128,
    resume_path: Optional[Path] = None,
    seed: Optional[int] = None,
) -> None:
    rng = random.Random(seed) if seed is not None else random.SystemRandom()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    start_game = 0
    weights_dict = _build_precalibrated_gm_weights()

    device = None
    model = None
    optimizer = None
    if HAS_TORCH:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = DameCacheeGMNet().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        print(f"[GM Trainer] PyTorch active on device={device}", flush=True)
    else:
        print("[GM Trainer] PyTorch unavailable locally -> pure-Python fallback mode", flush=True)

    if resume_path and resume_path.exists():
        if resume_path.suffix == ".pt" and HAS_TORCH and model is not None:
            ckpt = torch.load(resume_path, map_location=device)
            model.load_state_dict(ckpt["model_state_dict"])
            if "optimizer_state_dict" in ckpt and optimizer is not None:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_game = int(ckpt.get("games_trained", 0))
            weights_dict = _torch_to_weights_dict(model, float(ckpt.get("nn_weight", 0.36)))
        else:
            with resume_path.open("r", encoding="utf-8") as f:
                weights_dict = json.load(f)
            start_game = int(weights_dict.get("games_trained", 0))
            if HAS_TORCH and model is not None:
                _load_weights_dict_into_torch(model, weights_dict)
        print(f"[GM Trainer] Resumed from {resume_path} at game {start_game}", flush=True)
    elif HAS_TORCH and model is not None:
        _load_weights_dict_into_torch(model, weights_dict)

    agent = FastGMSelfPlayAgent(weights_dict, rng)
    replay: deque = deque(maxlen=60000)
    recent_w_cols: deque = deque(maxlen=3)
    recent_b_cols: deque = deque(maxlen=3)

    wins_w = wins_b = draws = 0
    total_plies = 0
    recent_loss = 0.0
    t_start = time.time()

    for g_idx in range(start_game + 1, start_game + games + 1):
        winner, plies, samples = simulate_gm_headless_game(
            agent,
            rng,
            max_moves=max_moves,
            recent_w_cols=recent_w_cols,
            recent_b_cols=recent_b_cols,
        )
        if winner == "white":
            wins_w += 1
        elif winner == "black":
            wins_b += 1
        else:
            draws += 1
        total_plies += plies
        replay.extend(samples)

        if HAS_TORCH and model is not None and optimizer is not None and len(replay) >= batch_size:
            batch = rng.sample(list(replay), batch_size)
            if HAS_NUMPY:
                x_np = np.zeros((batch_size, GM_INPUT_DIM), dtype=np.float32)
                y_v = np.zeros((batch_size,), dtype=np.float32)
                y_f = np.zeros((batch_size,), dtype=np.int64)
                y_t = np.zeros((batch_size,), dtype=np.int64)
                for bi, (feats, tgt, fsq, tsq) in enumerate(batch):
                    for idx, val in feats:
                        x_np[bi, idx] = val
                    y_v[bi] = tgt
                    y_f[bi] = fsq
                    y_t[bi] = tsq
                xt = torch.from_numpy(x_np).to(device)
                yv = torch.from_numpy(y_v).to(device)
                yf = torch.from_numpy(y_f).to(device)
                yt = torch.from_numpy(y_t).to(device)
            else:
                xt = torch.zeros((batch_size, GM_INPUT_DIM), dtype=torch.float32, device=device)
                yv = torch.tensor([b[1] for b in batch], dtype=torch.float32, device=device)
                yf = torch.tensor([b[2] for b in batch], dtype=torch.long, device=device)
                yt = torch.tensor([b[3] for b in batch], dtype=torch.long, device=device)
                for bi, (feats, _, _, _) in enumerate(batch):
                    for idx, val in feats:
                        xt[bi, idx] = val

            model.train()
            optimizer.zero_grad()
            pred_v, pred_p = model(xt)
            loss_v = F.mse_loss(pred_v, yv)
            loss_p = 0.5 * (F.cross_entropy(pred_p[:, :64], yf) + F.cross_entropy(pred_p[:, 64:], yt))
            loss = loss_v + 0.40 * loss_p
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            recent_loss = float(loss.item())

            if g_idx % 25 == 0:
                weights_dict = _torch_to_weights_dict(model, 0.36)
                agent.load_from_dict(weights_dict)
        else:
            recent_loss = _update_sparse_python_gm(weights_dict, samples, lr=lr)

        played = g_idx - start_game
        if played % 50 == 0 or g_idx == start_game + games:
            elapsed = time.time() - t_start
            avg_moves = (total_plies / max(1, played)) / 2.0
            print(
                f"[GM SelfPlay] games={g_idx} W/B/D={wins_w}/{wins_b}/{draws} "
                f"avg_moves={avg_moves:.1f} loss={recent_loss:.4f} elapsed={elapsed:.1f}s",
                flush=True,
            )

        if checkpoint_every > 0 and g_idx % checkpoint_every == 0:
            ckpt_paths: List[Path] = []
            if HAS_TORCH and model is not None and optimizer is not None:
                weights_dict = _torch_to_weights_dict(model, 0.36)
                ckpt_pt = CKPT_DIR / f"dame_cachee_gm_ckpt_{g_idx}.pt"
                torch.save(
                    {
                        "games_trained": g_idx,
                        "nn_weight": 0.36,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                    },
                    ckpt_pt,
                )
                ckpt_paths.append(ckpt_pt)
            ckpt_json = CKPT_DIR / f"dame_cachee_gm_ckpt_{g_idx}.json"
            export_gm_json_from_dict(weights_dict, ckpt_json, g_idx)
            ckpt_paths.append(ckpt_json)
            print(f"[GM Checkpoint] Saved {ckpt_json.name} ({ckpt_json.stat().st_size / 1024:.0f} KB)", flush=True)

    final_games = start_game + games
    exported_paths: List[Path] = []
    if HAS_TORCH and model is not None:
        weights_dict = _torch_to_weights_dict(model, 0.36)
        GM_MODEL_PT_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "games_trained": final_games,
                "nn_weight": 0.36,
                "model_state_dict": model.state_dict(),
            },
            GM_MODEL_PT_PATH,
        )
        exported_paths.append(GM_MODEL_PT_PATH)
        print(f"[GM Export] Saved {GM_MODEL_PT_PATH} ({GM_MODEL_PT_PATH.stat().st_size / 1024:.0f} KB)", flush=True)

    export_gm_json_from_dict(weights_dict, GM_MODEL_PATH, final_games)
    exported_paths.append(GM_MODEL_PATH)
    print(f"[GM Export] Saved {GM_MODEL_PATH} ({GM_MODEL_PATH.stat().st_size / 1024:.0f} KB)", flush=True)

    _copy_to_kaggle_working(exported_paths)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Dame Cachée Grand Master (~2500–2700 Elo) bot.")
    parser.add_argument("--games", type=int, default=8000, help="Number of self-play games to run.")
    parser.add_argument("--checkpoint-every", type=int, default=500, help="Save checkpoint every N games.")
    parser.add_argument("--max-moves", type=int, default=180, help="Anti-loop move cap per game.")
    parser.add_argument("--lr", type=float, default=8e-4, help="Learning rate.")
    parser.add_argument("--batch-size", type=int, default=128, help="PyTorch mini-batch size.")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint (.pt or .json) to resume from.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed (default: OS entropy).")
    parser.add_argument(
        "--precalibrate-only",
        action="store_true",
        help="Generate initial playable models/dame_cachee_bot_2600.json weights and exit.",
    )
    args = parser.parse_args()

    if args.precalibrate_only:
        path = create_precalibrated_gm_model(GM_MODEL_PATH)
        print(f"[GM Precalibrate] Wrote {path} ({path.stat().st_size / 1024:.0f} KB)", flush=True)
        _copy_to_kaggle_working([path])
        return

    resume_path = Path(args.resume) if args.resume else None
    train(
        games=args.games,
        checkpoint_every=args.checkpoint_every,
        max_moves=args.max_moves,
        lr=args.lr,
        batch_size=args.batch_size,
        resume_path=resume_path,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
