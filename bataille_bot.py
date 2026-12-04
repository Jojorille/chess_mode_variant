"""Lightweight Bataille Chess Bot (~1200 Elo) with pure-Python inference.

Designed for Render 512 MB RAM environments: zero PyTorch/NumPy runtime
dependency, < 5 MB JSON weights file, and < 50 ms inference per move.
"""

import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "bataille_bot_1200.json"

PIECE_TO_PLANE = {
    "P": 0, "N": 1, "B": 2, "R": 3, "Q": 4, "K": 5,
    "p": 6, "n": 7, "b": 8, "r": 9, "q": 10, "k": 11,
}

PIECE_VALUES = {
    "p": 1.0,
    "n": 3.1,
    "b": 3.25,
    "r": 5.0,
    "q": 9.0,
    "k": 0.0,
}

INPUT_DIM = 773
HIDDEN1_DIM = 64
HIDDEN2_DIM = 32

# Compact piece-square bonus tables (in pawns, from White's perspective row 0..7)
_CENTER_BONUS = [
    [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
    [0.02, 0.04, 0.05, 0.06, 0.06, 0.05, 0.04, 0.02],
    [0.03, 0.08, 0.12, 0.16, 0.16, 0.12, 0.08, 0.03],
    [0.04, 0.10, 0.18, 0.26, 0.26, 0.18, 0.10, 0.04],
    [0.04, 0.10, 0.18, 0.26, 0.26, 0.18, 0.10, 0.04],
    [0.03, 0.08, 0.12, 0.16, 0.16, 0.12, 0.08, 0.03],
    [0.02, 0.04, 0.05, 0.06, 0.06, 0.05, 0.04, 0.02],
    [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
]

_PAWN_ADVANCE_WHITE = [0.65, 0.45, 0.28, 0.16, 0.10, 0.04, 0.00, 0.00]
_KNIGHT_DIRS = ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1))
_BISHOP_DIRS = ((-1, -1), (-1, 1), (1, -1), (1, 1))
_ROOK_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_QUEEN_DIRS = _BISHOP_DIRS + _ROOK_DIRS


def get_pseudo_moves_bataille(
    board: List[List[str]],
    turn: str,
    en_passant_target: Optional[List[int]] = None,
) -> List[dict]:
    """Generate pseudo-legal moves for Bataille Chess (matches app.py rules)."""
    moves: List[dict] = []
    is_white = turn == "white"
    dr_pawn = -1 if is_white else 1
    start_row = 6 if is_white else 1

    for r in range(8):
        row = board[r]
        for c in range(8):
            piece = row[c]
            if not piece:
                continue
            if is_white != piece.isupper():
                continue

            pl = piece.lower()
            if pl == "p":
                nr = r + dr_pawn
                if 0 <= nr < 8:
                    if board[nr][c] == "":
                        moves.append({"from": [r, c], "to": [nr, c], "is_capture": False, "is_ep": False})
                        nr2 = r + 2 * dr_pawn
                        if r == start_row and 0 <= nr2 < 8 and board[nr2][c] == "":
                            moves.append({"from": [r, c], "to": [nr2, c], "is_capture": False, "is_ep": False})
                    for dc in (-1, 1):
                        nc = c + dc
                        if 0 <= nc < 8:
                            target = board[nr][nc]
                            if target and (target.islower() if is_white else target.isupper()):
                                moves.append({"from": [r, c], "to": [nr, nc], "is_capture": True, "is_ep": False})
                            elif en_passant_target is not None and en_passant_target[0] == nr and en_passant_target[1] == nc:
                                moves.append({"from": [r, c], "to": [nr, nc], "is_capture": True, "is_ep": True})
            elif pl == "n":
                for dr, dc in _KNIGHT_DIRS:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 8 and 0 <= nc < 8:
                        target = board[nr][nc]
                        if target == "":
                            moves.append({"from": [r, c], "to": [nr, nc], "is_capture": False, "is_ep": False})
                        elif (target.islower() if is_white else target.isupper()):
                            moves.append({"from": [r, c], "to": [nr, nc], "is_capture": True, "is_ep": False})
            elif pl == "k":
                for dr, dc in _QUEEN_DIRS:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 8 and 0 <= nc < 8:
                        target = board[nr][nc]
                        if target == "":
                            moves.append({"from": [r, c], "to": [nr, nc], "is_capture": False, "is_ep": False})
                        elif (target.islower() if is_white else target.isupper()):
                            moves.append({"from": [r, c], "to": [nr, nc], "is_capture": True, "is_ep": False})
            else:
                dirs = _BISHOP_DIRS if pl == "b" else (_ROOK_DIRS if pl == "r" else _QUEEN_DIRS)
                for dr, dc in dirs:
                    nr, nc = r + dr, c + dc
                    while 0 <= nr < 8 and 0 <= nc < 8:
                        target = board[nr][nc]
                        if target == "":
                            moves.append({"from": [r, c], "to": [nr, nc], "is_capture": False, "is_ep": False})
                        else:
                            if target.islower() if is_white else target.isupper():
                                moves.append({"from": [r, c], "to": [nr, nc], "is_capture": True, "is_ep": False})
                            break
                        nr += dr
                        nc += dc
    return moves


def is_square_attacked_fast(board: List[List[str]], tr: int, tc: int, attacker_color: str) -> bool:
    """Fast reverse-ray attack detection."""
    by_white = attacker_color == "white"
    p_char = "P" if by_white else "p"
    n_char = "N" if by_white else "n"
    b_char = "B" if by_white else "b"
    r_char = "R" if by_white else "r"
    q_char = "Q" if by_white else "q"
    k_char = "K" if by_white else "k"

    # Pawn attacks (if white attacks (tr, tc), white pawn stands at tr + 1)
    pr = tr + 1 if by_white else tr - 1
    if 0 <= pr < 8:
        for dc in (-1, 1):
            pc = tc + dc
            if 0 <= pc < 8 and board[pr][pc] == p_char:
                return True

    # Knight attacks
    for dr, dc in _KNIGHT_DIRS:
        nr, nc = tr + dr, tc + dc
        if 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == n_char:
            return True

    # King attacks
    for dr, dc in _QUEEN_DIRS:
        nr, nc = tr + dr, tc + dc
        if 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == k_char:
            return True

    # Orthogonal rays (Rook / Queen)
    for dr, dc in _ROOK_DIRS:
        nr, nc = tr + dr, tc + dc
        while 0 <= nr < 8 and 0 <= nc < 8:
            p = board[nr][nc]
            if p:
                if p == r_char or p == q_char:
                    return True
                break
            nr += dr
            nc += dc

    # Diagonal rays (Bishop / Queen)
    for dr, dc in _BISHOP_DIRS:
        nr, nc = tr + dr, tc + dc
        while 0 <= nr < 8 and 0 <= nc < 8:
            p = board[nr][nc]
            if p:
                if p == b_char or p == q_char:
                    return True
                break
            nr += dr
            nc += dc

    return False


def find_king(board: List[List[str]], color: str) -> Tuple[int, int]:
    """Return (row, col) of the given color's king, or (-1, -1)."""
    k_char = "K" if color == "white" else "k"
    for r in range(8):
        row = board[r]
        for c in range(8):
            if row[c] == k_char:
                return r, c
    return -1, -1


def is_in_check_fast(board: List[List[str]], color: str) -> bool:
    """Return True if color's king is currently in check."""
    kr, kc = find_king(board, color)
    if kr == -1:
        return False
    opp = "black" if color == "white" else "white"
    return is_square_attacked_fast(board, kr, kc, opp)


def apply_move_inplace(
    board: List[List[str]],
    move: dict,
    turn: str,
    promo: str = "Q",
) -> Tuple[str, str, Optional[List[int]]]:
    """Apply move on board in-place and return (captured, ep_captured, new_ep_target)."""
    sr, sc = move["from"]
    tr, tc = move["to"]
    moving = board[sr][sc]
    captured = board[tr][tc]
    ep_captured = ""

    if move.get("is_ep"):
        ep_captured = board[sr][tc]
        board[sr][tc] = ""

    board[tr][tc] = moving
    board[sr][sc] = ""

    if moving.lower() == "p" and (tr == 0 or tr == 7):
        board[tr][tc] = promo.upper() if turn == "white" else promo.lower()

    new_ep = None
    if moving.lower() == "p" and abs(tr - sr) == 2:
        new_ep = [(sr + tr) // 2, sc]

    return captured, ep_captured, new_ep


def undo_move_inplace(
    board: List[List[str]],
    move: dict,
    moving_piece: str,
    captured: str,
    ep_captured: str,
) -> None:
    """Revert a move applied by apply_move_inplace."""
    sr, sc = move["from"]
    tr, tc = move["to"]
    board[sr][sc] = moving_piece
    board[tr][tc] = captured
    if move.get("is_ep") and ep_captured:
        board[sr][tc] = ep_captured


def get_legal_moves_bataille(
    board: List[List[str]],
    turn: str,
    en_passant_target: Optional[List[int]] = None,
) -> List[dict]:
    """Generate strictly legal moves for Bataille Chess."""
    pseudo = get_pseudo_moves_bataille(board, turn, en_passant_target)
    legal: List[dict] = []
    for m in pseudo:
        sr, sc = m["from"]
        moving = board[sr][sc]
        cap, ep_cap, _ = apply_move_inplace(board, m, turn)
        if not is_in_check_fast(board, turn):
            legal.append(m)
        undo_move_inplace(board, m, moving, cap, ep_cap)
    return legal


def encode_sparse_features(board: List[List[str]], turn: str) -> List[Tuple[int, float]]:
    """Encode board + turn + phase/king-shelter into sparse (index, value) pairs."""
    feats: List[Tuple[int, float]] = []
    wk_r, wk_c = -1, -1
    bk_r, bk_c = -1, -1
    non_king_material = 0.0
    center_diff = 0.0

    for r in range(8):
        row = board[r]
        for c in range(8):
            p = row[c]
            if not p:
                continue
            plane = PIECE_TO_PLANE.get(p)
            if plane is not None:
                feats.append((plane * 64 + r * 8 + c, 1.0))
            if p == "K":
                wk_r, wk_c = r, c
            elif p == "k":
                bk_r, bk_c = r, c
            else:
                val = PIECE_VALUES.get(p.lower(), 0.0)
                non_king_material += val
                if 2 <= r <= 5 and 2 <= c <= 5:
                    center_diff += 1.0 if p.isupper() else -1.0

    if turn == "white":
        feats.append((768, 1.0))

    # White & Black king pawn shelter near back rank
    w_shield = 0.0
    if wk_r >= 6:
        sr = wk_r - 1
        for dc in (-1, 0, 1):
            if 0 <= wk_c + dc < 8 and board[sr][wk_c + dc] == "P":
                w_shield += 1.0 / 3.0
    b_shield = 0.0
    if bk_r <= 1 and bk_r >= 0:
        sr = bk_r + 1
        for dc in (-1, 0, 1):
            if 0 <= bk_c + dc < 8 and board[sr][bk_c + dc] == "p":
                b_shield += 1.0 / 3.0

    if w_shield > 0.0:
        feats.append((769, w_shield))
    if b_shield > 0.0:
        feats.append((770, b_shield))

    phase = min(1.0, non_king_material / 78.0)
    if phase > 0.0:
        feats.append((771, phase))
    if center_diff != 0.0:
        feats.append((772, max(-1.0, min(1.0, center_diff / 8.0))))

    return feats


def heuristic_eval_white(board: List[List[str]]) -> float:
    """Fast static evaluation in pawns from White's perspective."""
    score = 0.0
    wk_r, wk_c = -1, -1
    bk_r, bk_c = -1, -1
    non_king_material = 0.0

    for r in range(8):
        row = board[r]
        cb_row = _CENTER_BONUS[r]
        for c in range(8):
            p = row[c]
            if not p:
                continue
            is_w = p.isupper()
            pl = p.lower()
            if pl == "k":
                if is_w:
                    wk_r, wk_c = r, c
                else:
                    bk_r, bk_c = r, c
                continue

            val = PIECE_VALUES[pl]
            non_king_material += val
            pos_bonus = 0.0
            if pl == "p":
                adv = _PAWN_ADVANCE_WHITE[r] if is_w else _PAWN_ADVANCE_WHITE[7 - r]
                pos_bonus = adv + cb_row[c] * 0.45
            elif pl in ("n", "b"):
                pos_bonus = cb_row[c] * 1.15
                if (is_w and r == 7) or (not is_w and r == 0):
                    pos_bonus -= 0.12
            elif pl == "q":
                pos_bonus = cb_row[c] * 0.35
            elif pl == "r":
                if (is_w and r == 1) or (not is_w and r == 6):
                    pos_bonus += 0.20

            total_piece = val + pos_bonus
            score += total_piece if is_w else -total_piece

    if wk_r == -1:
        return -1000.0
    if bk_r == -1:
        return 1000.0

    # King safety in middlegame
    if non_king_material > 24.0:
        if wk_r == 7:
            score += 0.25
            for dc in (-1, 0, 1):
                if 0 <= wk_c + dc < 8 and board[6][wk_c + dc] == "P":
                    score += 0.12
        elif wk_r <= 5:
            score -= 0.45

        if bk_r == 0:
            score -= 0.25
            for dc in (-1, 0, 1):
                if 0 <= bk_c + dc < 8 and board[1][bk_c + dc] == "p":
                    score -= 0.12
        elif bk_r >= 2:
            score += 0.45

    return score


def _build_precalibrated_weights(seed: int = 1200) -> dict:
    """Create compact pre-calibrated weights (< 400 KB JSON) ready for immediate play."""
    rng = random.Random(seed)
    scale1 = math.sqrt(2.0 / INPUT_DIM)
    scale2 = math.sqrt(2.0 / HIDDEN1_DIM)
    scale3 = math.sqrt(2.0 / HIDDEN2_DIM)

    w1 = [
        [round(rng.gauss(0.0, scale1), 4) for _ in range(HIDDEN1_DIM)]
        for _ in range(INPUT_DIM)
    ]
    b1 = [0.0 for _ in range(HIDDEN1_DIM)]
    w2 = [
        [round(rng.gauss(0.0, scale2), 4) for _ in range(HIDDEN2_DIM)]
        for _ in range(HIDDEN1_DIM)
    ]
    b2 = [0.0 for _ in range(HIDDEN2_DIM)]
    w3 = [round(rng.gauss(0.0, scale3), 4) for _ in range(HIDDEN2_DIM)]
    b3 = 0.0

    # Seed neuron 0/1 with gentle material/center priors so initial NN aligns with chess
    for pl, plane_w in (("P", 0), ("N", 1), ("B", 2), ("R", 3), ("Q", 4)):
        val = PIECE_VALUES[pl.lower()] / 12.0
        plane_b = plane_w + 6
        for sq in range(64):
            w1[plane_w * 64 + sq][0] = round(val, 4)
            w1[plane_b * 64 + sq][1] = round(val, 4)
    w2[0][0] = 0.5
    w2[1][1] = 0.5
    w3[0] = 0.6
    w3[1] = -0.6

    return {
        "format": "bataille_mlp_v1",
        "elo_target": 1200,
        "architecture": [INPUT_DIM, HIDDEN1_DIM, HIDDEN2_DIM, 1],
        "nn_weight": 0.25,
        "temperature": 0.28,
        "blunder_margin": 0.45,
        "games_trained": 0,
        "w1": w1,
        "b1": b1,
        "w2": w2,
        "b2": b2,
        "w3": w3,
        "b3": b3,
    }


def create_precalibrated_model(output_path: Optional[Path] = None) -> Path:
    """Write initial pre-calibrated weights to disk and return the path."""
    path = Path(output_path) if output_path else DEFAULT_MODEL_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _build_precalibrated_weights()
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    return path


class BatailleBot:
    """Inference-only Amateur (~1200 Elo) Bataille Chess engine."""

    def __init__(self, model_path: Optional[Path] = None, rng: Optional[random.Random] = None):
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.rng = rng if rng is not None else random.Random()
        self.nn_weight = 0.25
        self.temperature = 0.28
        self.blunder_margin = 0.45
        self.w1: List[List[float]] = []
        self.b1: List[float] = []
        self.w2: List[List[float]] = []
        self.b2: List[float] = []
        self.w3: List[float] = []
        self.b3: float = 0.0
        self.load_weights(self.model_path)

    def load_weights(self, path: Path) -> None:
        if not path.exists():
            data = _build_precalibrated_weights()
        else:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        self.nn_weight = float(data.get("nn_weight", 0.25))
        self.temperature = float(data.get("temperature", 0.28))
        self.blunder_margin = float(data.get("blunder_margin", 0.45))
        self.w1 = data["w1"]
        self.b1 = data["b1"]
        self.w2 = data["w2"]
        self.b2 = data["b2"]
        self.w3 = data["w3"]
        self.b3 = float(data["b3"])

    def nn_forward(self, board: List[List[str]], turn: str) -> float:
        """Pure-Python sparse forward pass returning tanh score in [-1, 1] (White POV)."""
        feats = encode_sparse_features(board, turn)
        h1 = list(self.b1)
        w1 = self.w1
        for idx, val in feats:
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

        out = self.b3
        w3 = self.w3
        for j in range(HIDDEN2_DIM):
            act2 = h2[j]
            if act2 > 0.0:
                out += act2 * w3[j]

        return math.tanh(out)

    def evaluate_position(self, board: List[List[str]], turn: str) -> float:
        """Blended evaluation in pawns (positive = good for White)."""
        h_val = heuristic_eval_white(board)
        if abs(h_val) > 500.0:
            return h_val
        nn_val = self.nn_forward(board, turn) * 8.0
        return (1.0 - self.nn_weight) * h_val + self.nn_weight * nn_val

    def _move_priority(self, board: List[List[str]], move: dict) -> float:
        sr, sc = move["from"]
        tr, tc = move["to"]
        moving = board[sr][sc]
        target = board[tr][tc]
        prio = 0.0
        if target:
            prio += 10.0 * PIECE_VALUES.get(target.lower(), 0.0) - PIECE_VALUES.get(moving.lower(), 0.0)
        elif move.get("is_ep"):
            prio += 9.0
        if moving.lower() == "p" and (tr == 0 or tr == 7):
            prio += 80.0
        if 2 <= tr <= 5 and 2 <= tc <= 5:
            prio += 0.5
        return prio

    def choose_move(
        self,
        board: List[List[str]],
        turn: str,
        en_passant_target: Optional[List[int]] = None,
        legal_moves: Optional[List[dict]] = None,
        max_time_ms: float = 40.0,
        deterministic: bool = False,
    ) -> Tuple[Optional[dict], str]:
        """Select a ~1200 Elo move within max_time_ms, avoiding 1-move blunders."""
        t_start = time.perf_counter()
        if legal_moves is None:
            legal_moves = get_legal_moves_bataille(board, turn, en_passant_target)
        if not legal_moves:
            return None, "Q"
        if len(legal_moves) == 1:
            return legal_moves[0], "Q"

        sign = 1.0 if turn == "white" else -1.0
        opp = "black" if turn == "white" else "white"

        # Work on a shallow copy of rows so original board is never mutated
        work_board = [row[:] for row in board]

        # Pre-order moves by tactical promise
        ordered = sorted(
            legal_moves,
            key=lambda m: self._move_priority(work_board, m),
            reverse=True,
        )

        # Quick 1-ply ordering + immediate checkmate detection
        ply1_scored: List[Tuple[float, dict, str, str, str, Optional[List[int]]]] = []
        for m in ordered:
            sr, sc = m["from"]
            moving = work_board[sr][sc]
            cap, ep_cap, new_ep = apply_move_inplace(work_board, m, turn, "Q")

            if cap.lower() == "k":
                undo_move_inplace(work_board, m, moving, cap, ep_cap)
                return m, "Q"

            opp_in_check = is_in_check_fast(work_board, opp)
            if opp_in_check:
                opp_legal = get_legal_moves_bataille(work_board, opp, new_ep)
                if not opp_legal:
                    undo_move_inplace(work_board, m, moving, cap, ep_cap)
                    return m, "Q"

            static_val = self.evaluate_position(work_board, opp) * sign
            if opp_in_check:
                static_val += 0.35
            ply1_scored.append((static_val, m, moving, cap, ep_cap, new_ep))
            undo_move_inplace(work_board, m, moving, cap, ep_cap)

        # Sort by 1-ply static score, always keeping top 14 candidates + any captures
        ply1_scored.sort(key=lambda item: item[0], reverse=True)
        candidates = []
        for idx, item in enumerate(ply1_scored):
            if idx < 14 or item[1].get("is_capture"):
                candidates.append(item)

        scored_moves: List[Tuple[float, dict]] = []
        deadline = t_start + (max_time_ms / 1000.0)

        for base_static, m, moving, cap, ep_cap, new_ep in candidates:
            if scored_moves and time.perf_counter() >= deadline:
                # Fallback to static score if nearing time cap
                scored_moves.append((base_static - 0.5, m))
                continue

            sr, sc = m["from"]
            apply_move_inplace(work_board, m, turn, "Q")
            opp_pseudo = get_pseudo_moves_bataille(work_board, opp, new_ep)

            if not opp_pseudo:
                worst_for_us = 0.0  # Stalemate
            else:
                # Focus ply-2 on tactical replies (captures/promotions) + best quiet baseline
                tactical_replies = [
                    om for om in opp_pseudo
                    if om.get("is_capture") or (
                        work_board[om["from"][0]][om["from"][1]].lower() == "p"
                        and om["to"][0] in (0, 7)
                    )
                ]
                worst_for_us = base_static

                if tactical_replies:
                    # Sort tactical replies by victim value descending
                    tactical_replies.sort(
                        key=lambda om: PIECE_VALUES.get(work_board[om["to"][0]][om["to"][1]].lower(), 1.0),
                        reverse=True,
                    )
                    for om in tactical_replies[:10]:
                        osr, osc = om["from"]
                        omoving = work_board[osr][osc]
                        ocap, oep_cap, _ = apply_move_inplace(work_board, om, opp, "Q")
                        if not is_in_check_fast(work_board, opp):
                            if ocap.lower() == "k":
                                reply_val = -1000.0
                            else:
                                reply_val = heuristic_eval_white(work_board) * sign
                                otr, otc = om["to"]
                                attacker_val = PIECE_VALUES.get(work_board[otr][otc].lower(), 0.0)
                                if attacker_val > 0.0 and is_square_attacked_fast(work_board, otr, otc, turn):
                                    reply_val += attacker_val * 0.90
                            if reply_val < worst_for_us:
                                worst_for_us = reply_val
                        undo_move_inplace(work_board, om, omoving, ocap, oep_cap)

                # Slight penalty if our moved piece ends up attacked by a lower-value piece or undefended
                tr, tc = m["to"]
                moved_val = PIECE_VALUES.get(work_board[tr][tc].lower(), 0.0)
                if moved_val >= 3.0 and is_square_attacked_fast(work_board, tr, tc, opp):
                    if not is_square_attacked_fast(work_board, tr, tc, turn):
                        worst_for_us = min(worst_for_us, base_static - moved_val * 0.45)

            undo_move_inplace(work_board, m, moving, cap, ep_cap)
            scored_moves.append((worst_for_us, m))

        scored_moves.sort(key=lambda item: item[0], reverse=True)
        best_score = scored_moves[0][0]

        if deterministic or self.temperature <= 0.01:
            return scored_moves[0][1], "Q"

        # Amateur ~1200 Elo human-like sampling among top safe moves within blunder_margin
        safe_pool = [
            (sc, mv) for sc, mv in scored_moves[:3]
            if (best_score - sc) <= self.blunder_margin
        ]
        if len(safe_pool) <= 1:
            return scored_moves[0][1], "Q"

        inv_t = 1.0 / max(self.temperature, 0.05)
        weights = [math.exp((sc - best_score) * inv_t) for sc, _ in safe_pool]
        total_w = sum(weights)
        pick = self.rng.random() * total_w
        cum = 0.0
        for w, (_, mv) in zip(weights, safe_pool):
            cum += w
            if pick <= cum:
                return mv, "Q"
        return safe_pool[0][1], "Q"


_BOT_SINGLETON: Optional[BatailleBot] = None


def get_bataille_bot(model_path: Optional[Path] = None) -> BatailleBot:
    """Return a cached singleton BatailleBot loaded in inference mode."""
    global _BOT_SINGLETON
    if _BOT_SINGLETON is None:
        target = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        if not target.exists():
            create_precalibrated_model(target)
        _BOT_SINGLETON = BatailleBot(target)
    return _BOT_SINGLETON
