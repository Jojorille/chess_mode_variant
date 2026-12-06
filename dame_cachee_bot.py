"""Lightweight Dame Cachée (Hidden Queen) Bot (~1200 Elo) with pure-Python inference.

Designed for Render 512 MB RAM environments and strict incomplete-information
play:
- Zero-cheat isolation: the decision engine never reads which opponent pawn
  holds the enemy Hidden Queen until it is officially revealed.
- Probabilistic belief tracking: maintains a normalized probability map over
  unrevealed opponent pawns (initialized at 1/8 per pawn) updated dynamically
  on moves, captures, and reveals.
- Pure-Python sparse forward pass (< 5 MB JSON weights, < 50 ms per move).
"""

import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "dame_cachee_bot_1200.json"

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

# An unrevealed Hidden Queen pawn is worth nearly a Queen, plus stealth flexibility.
HIDDEN_QUEEN_SELF_VALUE = 7.6
EARLY_REVEAL_PLY_LIMIT = 14
EARLY_REVEAL_PENALTY = 3.0

# 768 (12x64 observed board) + 64 (own HQ) + 64 (opp HQ belief) + 11 scalars = 907
INPUT_DIM = 907
HIDDEN1_DIM = 64
HIDDEN2_DIM = 32

# Realistic weighted host pawn distribution across files a..h (cols 0..7):
# Favors central/semi-central & flank surprise lines while staying unpredictable.
HOST_PAWN_COL_WEIGHTS = (0.07, 0.12, 0.16, 0.18, 0.18, 0.15, 0.09, 0.05)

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

_PAWN_ADVANCE_WHITE = [0.60, 0.42, 0.26, 0.15, 0.09, 0.04, 0.00, 0.00]
_KNIGHT_DIRS = ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1))
_BISHOP_DIRS = ((-1, -1), (-1, 1), (1, -1), (1, 1))
_ROOK_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_QUEEN_DIRS = _BISHOP_DIRS + _ROOK_DIRS


def choose_hidden_queen_pawn(color: str, rng: Optional[random.Random] = None) -> List[int]:
    """Secretly pick one of the 8 starting pawns to host the Hidden Queen."""
    r = rng if rng is not None else random
    row = 6 if color == "white" else 1
    col = r.choices(range(8), weights=HOST_PAWN_COL_WEIGHTS, k=1)[0]
    return [row, col]


class OpponentHQBeliefTracker:
    """Maintains an anti-cheat probability distribution over opponent pawns.

    Initialized at 1/8 per starting opponent pawn and updated strictly from
    publicly observable events (observed moves, captures, and official reveal).
    """

    def __init__(self, observer_color: str):
        self.observer_color = observer_color if observer_color in ("white", "black") else "white"
        self.opp_color = "black" if self.observer_color == "white" else "white"
        self.probs: Dict[Tuple[int, int], float] = {}
        self.opp_hq_revealed: bool = False
        self.reset()

    def reset(self) -> None:
        start_row = 1 if self.opp_color == "black" else 6
        self.probs = {(start_row, c): 1.0 / 8.0 for c in range(8)}
        self.opp_hq_revealed = False

    def _renormalize(self) -> None:
        if self.opp_hq_revealed:
            self.probs.clear()
            return
        total = sum(v for v in self.probs.values() if v > 0.0)
        if total <= 0.0:
            self.probs.clear()
            self.opp_hq_revealed = True
            return
        for k in list(self.probs.keys()):
            val = self.probs[k] / total
            if val <= 0.0:
                del self.probs[k]
            else:
                self.probs[k] = val

    def on_opponent_move(
        self,
        sr: int,
        sc: int,
        tr: int,
        tc: int,
        revealed_flag: bool = False,
        is_promotion: bool = False,
        is_capture: bool = False,
    ) -> None:
        """Update belief strictly from the opponent's visible move."""
        if revealed_flag:
            self.opp_hq_revealed = True
            self.probs.clear()
            return

        if self.opp_hq_revealed:
            return

        pos = (sr, sc)
        if pos in self.probs:
            p_mass = self.probs.pop(pos)
            if is_promotion:
                # A pawn that reached the last rank and promoted normally cannot be an unrevealed HQ.
                self._renormalize()
                return
            # Mild Bayesian behavioral bump if a pawn pushes aggressively into enemy half or captures
            opp_forward_depth = tr if self.opp_color == "black" else (7 - tr)
            suspicion_factor = 1.0
            if opp_forward_depth >= 4:
                suspicion_factor *= 1.18
            if is_capture:
                suspicion_factor *= 1.12
            self.probs[(tr, tc)] = p_mass * suspicion_factor
            self._renormalize()

    def on_capture_at(self, r: int, c: int, was_opp_hq_revealed: bool = False) -> None:
        """Remove a captured opponent pawn from candidate squares and renormalize."""
        if was_opp_hq_revealed:
            self.opp_hq_revealed = True
            self.probs.clear()
            return
        if self.opp_hq_revealed:
            return
        if (r, c) in self.probs:
            del self.probs[(r, c)]
            self._renormalize()

    def sync_with_observed_board(self, observed_board: List[List[str]], opp_hq_revealed: bool) -> None:
        """Reconcile tracker with the current masked board (e.g. after reconnect or reset)."""
        if opp_hq_revealed:
            self.opp_hq_revealed = True
            self.probs.clear()
            return

        opp_pawn = "p" if self.opp_color == "black" else "P"
        if not self.probs and not self.opp_hq_revealed:
            # Reconstruct uniform prior across remaining opponent pawns if needed
            for r in range(8):
                for c in range(8):
                    if observed_board[r][c] == opp_pawn:
                        self.probs[(r, c)] = 1.0
            self._renormalize()
            return

        changed = False
        for sq in list(self.probs.keys()):
            r, c = sq
            if observed_board[r][c] != opp_pawn:
                del self.probs[sq]
                changed = True
        if changed:
            self._renormalize()

    def to_grid(self) -> List[List[float]]:
        """Return an 8x8 matrix of probabilities in [0.0, 1.0]."""
        grid = [[0.0] * 8 for _ in range(8)]
        if self.opp_hq_revealed:
            return grid
        for (r, c), prob in self.probs.items():
            if 0 <= r < 8 and 0 <= c < 8:
                grid[r][c] = prob
        return grid


def _copy_castling_rights(castling_rights: Optional[dict]) -> Optional[dict]:
    if not castling_rights:
        return None
    return {
        c: dict(castling_rights.get(c) or {})
        for c in ("white", "black")
        if c in castling_rights
    }


def _pawn_like_moves(
    board: List[List[str]],
    r: int,
    c: int,
    turn: str,
    en_passant_target: Optional[List[int]],
    is_hq: bool,
) -> List[dict]:
    moves: List[dict] = []
    is_white = turn == "white"
    dr_pawn = -1 if is_white else 1
    start_row = 6 if is_white else 1

    if not is_hq:
        nr = r + dr_pawn
        if 0 <= nr < 8:
            if board[nr][c] == "":
                moves.append({"from": [r, c], "to": [nr, c], "is_capture": False, "is_ep": False, "hq_reveal": False})
                nr2 = r + 2 * dr_pawn
                if r == start_row and 0 <= nr2 < 8 and board[nr2][c] == "":
                    moves.append({"from": [r, c], "to": [nr2, c], "is_capture": False, "is_ep": False, "hq_reveal": False})
            for dc in (-1, 1):
                nc = c + dc
                if 0 <= nc < 8:
                    target = board[nr][nc]
                    if target and (target.islower() if is_white else target.isupper()):
                        moves.append({"from": [r, c], "to": [nr, nc], "is_capture": True, "is_ep": False, "hq_reveal": False})
                    elif en_passant_target is not None and en_passant_target[0] == nr and en_passant_target[1] == nc:
                        moves.append({"from": [r, c], "to": [nr, nc], "is_capture": True, "is_ep": True, "hq_reveal": False})
        return moves

    for dr, dc in _QUEEN_DIRS:
        for step in range(1, 8):
            nr, nc = r + dr * step, c + dc * step
            if not (0 <= nr < 8 and 0 <= nc < 8):
                break
            target = board[nr][nc]
            if target != "" and ((is_white and target.isupper()) or ((not is_white) and target.islower())):
                break
            is_enemy = target != ""
            is_pawn_like = False
            is_ep = False
            if dr == dr_pawn and dc == 0:
                if step == 1 and not is_enemy:
                    is_pawn_like = True
                elif step == 2 and r == start_row and not is_enemy and board[r + dr_pawn][c] == "":
                    is_pawn_like = True
            elif dr == dr_pawn and abs(dc) == 1 and step == 1:
                if is_enemy:
                    is_pawn_like = True
                elif en_passant_target is not None and en_passant_target[0] == nr and en_passant_target[1] == nc:
                    is_pawn_like = True
                    is_ep = True
                    is_enemy = True
            moves.append({
                "from": [r, c],
                "to": [nr, nc],
                "is_capture": is_enemy,
                "is_ep": is_ep,
                "hq_reveal": not is_pawn_like,
            })
            if is_enemy:
                break
    return moves


def get_pseudo_moves_hq(
    board: List[List[str]],
    turn: str,
    active_hq: Optional[List[int]],
    en_passant_target: Optional[List[int]] = None,
    castling_rights: Optional[dict] = None,
    enemy_hq: Optional[List[int]] = None,
) -> List[dict]:
    """Generate pseudo-legal moves matching app.py Hidden Queen rules.

    During bot inference, enemy_hq is strictly None (zero-cheat observed mode).
    """
    moves: List[dict] = []
    is_white = turn == "white"
    hq_pos = active_hq

    for r in range(8):
        row = board[r]
        for c in range(8):
            piece = row[c]
            if not piece or (is_white != piece.isupper()):
                continue
            pl = piece.lower()
            is_hq = hq_pos is not None and hq_pos[0] == r and hq_pos[1] == c
            if pl == "p" or is_hq:
                moves.extend(_pawn_like_moves(board, r, c, turn, en_passant_target, is_hq))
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

    # Castling moves
    if castling_rights:
        rights = castling_rights.get(turn)
        if rights:
            home_row = 7 if is_white else 0
            king_char = "K" if is_white else "k"
            rook_char = "R" if is_white else "r"
            opp = "black" if is_white else "white"
            king_col = next((col for col in range(8) if board[home_row][col] == king_char), None)
            if king_col is not None:
                for side, king_dest, rook_dest in (("kingside", 6, 5), ("queenside", 2, 3)):
                    rook_col = rights.get(side)
                    if rook_col is None or not (0 <= rook_col < 8):
                        continue
                    if board[home_row][rook_col] != rook_char:
                        continue
                    pmin = min(king_col, king_dest, rook_col, rook_dest)
                    pmax = max(king_col, king_dest, rook_col, rook_dest)
                    if any(board[home_row][col] != "" for col in range(pmin, pmax + 1) if col not in (king_col, rook_col)):
                        continue
                    k_step = 1 if king_dest >= king_col else -1
                    # Note: when enemy_hq is None (observed mode), only observed queen/pieces check castling squares
                    attacked = False
                    for col in range(king_col, king_dest + k_step, k_step):
                        if is_square_attacked_hq(board, home_row, col, opp, enemy_hq):
                            attacked = True
                            break
                    if not attacked:
                        moves.append({
                            "from": [home_row, king_col],
                            "to": [home_row, king_dest],
                            "is_capture": False,
                            "is_ep": False,
                            "is_castling": side,
                            "rook_from": [home_row, rook_col],
                            "rook_to": [home_row, rook_dest],
                        })

    return moves


def is_square_attacked_hq(
    board: List[List[str]],
    tr: int,
    tc: int,
    attacker_color: str,
    attacker_hq: Optional[List[int]] = None,
) -> bool:
    """Fast reverse-ray attack check, optionally treating attacker_hq as a Queen."""
    by_white = attacker_color == "white"
    p_char = "P" if by_white else "p"
    n_char = "N" if by_white else "n"
    b_char = "B" if by_white else "b"
    r_char = "R" if by_white else "r"
    q_char = "Q" if by_white else "q"
    k_char = "K" if by_white else "k"
    hq_r = attacker_hq[0] if attacker_hq else -1
    hq_c = attacker_hq[1] if attacker_hq else -1

    pr = tr + 1 if by_white else tr - 1
    if 0 <= pr < 8:
        for dc in (-1, 1):
            pc = tc + dc
            if 0 <= pc < 8 and board[pr][pc] == p_char:
                return True

    for dr, dc in _KNIGHT_DIRS:
        nr, nc = tr + dr, tc + dc
        if 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == n_char:
            return True

    for dr, dc in _QUEEN_DIRS:
        nr, nc = tr + dr, tc + dc
        if 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == k_char:
            return True

    for dr, dc in _ROOK_DIRS:
        nr, nc = tr + dr, tc + dc
        while 0 <= nr < 8 and 0 <= nc < 8:
            p = board[nr][nc]
            if p:
                if p == r_char or p == q_char or (nr == hq_r and nc == hq_c):
                    return True
                break
            nr += dr
            nc += dc

    for dr, dc in _BISHOP_DIRS:
        nr, nc = tr + dr, tc + dc
        while 0 <= nr < 8 and 0 <= nc < 8:
            p = board[nr][nc]
            if p:
                if p == b_char or p == q_char or (nr == hq_r and nc == hq_c):
                    return True
                break
            nr += dr
            nc += dc

    return False


def find_king(board: List[List[str]], color: str) -> Tuple[int, int]:
    k_char = "K" if color == "white" else "k"
    for r in range(8):
        row = board[r]
        for c in range(8):
            if row[c] == k_char:
                return r, c
    return -1, -1


def is_in_check_hq(
    board: List[List[str]],
    color: str,
    opp_hq: Optional[List[int]] = None,
) -> bool:
    kr, kc = find_king(board, color)
    if kr == -1:
        return False
    opp = "black" if color == "white" else "white"
    return is_square_attacked_hq(board, kr, kc, opp, opp_hq)


def apply_move_hq(
    board: List[List[str]],
    move: dict,
    turn: str,
    hidden_queen: Dict[str, Optional[List[int]]],
    hq_revealed: Dict[str, bool],
    castling_rights: Optional[dict],
    promo: str = "Q",
) -> Tuple[Optional[List[int]], Optional[dict]]:
    """Apply a move on a board copy/in-place and return (new_ep, undo_info)."""
    sr, sc = move["from"]
    tr, tc = move["to"]
    moving = board[sr][sc]
    captured = board[tr][tc]
    ep_captured = ""
    opp = "black" if turn == "white" else "white"

    prev_hq = {k: (list(v) if v else None) for k, v in hidden_queen.items()}
    prev_rev = dict(hq_revealed)
    prev_castling = _copy_castling_rights(castling_rights)
    rook_move = None

    if move.get("is_castling"):
        rf_r, rf_c = move["rook_from"]
        rt_r, rt_c = move["rook_to"]
        rook_piece = board[rf_r][rf_c]
        rook_move = (rf_r, rf_c, rt_r, rt_c, rook_piece)
        board[sr][sc] = ""
        board[rf_r][rf_c] = ""
        board[tr][tc] = moving
        board[rt_r][rt_c] = rook_piece
    else:
        if move.get("is_ep"):
            ep_captured = board[sr][tc]
            board[sr][tc] = ""
            if hidden_queen.get(opp) == [sr, tc]:
                hidden_queen[opp] = None
                hq_revealed[opp] = True
        elif captured:
            if hidden_queen.get(opp) == [tr, tc]:
                hidden_queen[opp] = None
                hq_revealed[opp] = True

        board[tr][tc] = moving
        board[sr][sc] = ""

        if hidden_queen.get(turn) == [sr, sc]:
            hidden_queen[turn] = [tr, tc]
            if move.get("hq_reveal"):
                hq_revealed[turn] = True
                board[tr][tc] = "Q" if turn == "white" else "q"

        if board[tr][tc].lower() == "p" and (tr == 0 or tr == 7):
            board[tr][tc] = promo.upper() if turn == "white" else promo.lower()
            if hidden_queen.get(turn) == [tr, tc]:
                hidden_queen[turn] = None
                hq_revealed[turn] = True

    if castling_rights is not None:
        home_row = 7 if turn == "white" else 0
        if moving.lower() == "k":
            castling_rights[turn] = {"kingside": None, "queenside": None}
        elif moving.lower() == "r" and sr == home_row and turn in castling_rights:
            for side in ("kingside", "queenside"):
                if castling_rights[turn].get(side) == sc:
                    castling_rights[turn][side] = None
        opp_home = 7 if opp == "white" else 0
        if tr == opp_home and opp in castling_rights:
            for side in ("kingside", "queenside"):
                if castling_rights[opp].get(side) == tc:
                    castling_rights[opp][side] = None

    new_ep = None
    if moving.lower() == "p" and abs(tr - sr) == 2:
        new_ep = [(sr + tr) // 2, sc]

    undo = {
        "from": (sr, sc),
        "to": (tr, tc),
        "moving": moving,
        "captured": captured,
        "ep_captured": ep_captured,
        "is_ep": bool(move.get("is_ep")),
        "rook_move": rook_move,
        "prev_hq": prev_hq,
        "prev_rev": prev_rev,
        "prev_castling": prev_castling,
    }
    return new_ep, undo


def undo_move_hq(
    board: List[List[str]],
    undo: dict,
    hidden_queen: Dict[str, Optional[List[int]]],
    hq_revealed: Dict[str, bool],
    castling_rights: Optional[dict],
) -> None:
    sr, sc = undo["from"]
    tr, tc = undo["to"]
    rook_move = undo["rook_move"]
    if rook_move is not None:
        rf_r, rf_c, rt_r, rt_c, rook_piece = rook_move
        board[tr][tc] = ""
        board[rt_r][rt_c] = ""
        board[sr][sc] = undo["moving"]
        board[rf_r][rf_c] = rook_piece
    else:
        board[sr][sc] = undo["moving"]
        board[tr][tc] = undo["captured"]
        if undo["is_ep"] and undo["ep_captured"]:
            board[sr][tc] = undo["ep_captured"]

    hidden_queen.clear()
    hidden_queen.update(undo["prev_hq"])
    hq_revealed.clear()
    hq_revealed.update(undo["prev_rev"])
    if castling_rights is not None and undo["prev_castling"] is not None:
        castling_rights.clear()
        castling_rights.update(undo["prev_castling"])


def get_legal_moves_hq(
    board: List[List[str]],
    turn: str,
    hidden_queen: Dict[str, Optional[List[int]]],
    en_passant_target: Optional[List[int]] = None,
    castling_rights: Optional[dict] = None,
) -> List[dict]:
    """Full legal move generator matching app.py Hidden Queen rules."""
    opp = "black" if turn == "white" else "white"
    pseudo = get_pseudo_moves_hq(
        board,
        turn,
        active_hq=hidden_queen.get(turn),
        en_passant_target=en_passant_target,
        castling_rights=castling_rights,
        enemy_hq=hidden_queen.get(opp),
    )
    legal: List[dict] = []
    hq_copy = {k: (list(v) if v else None) for k, v in hidden_queen.items()}
    rev_copy = {"white": False, "black": False}
    cr_copy = _copy_castling_rights(castling_rights)

    for m in pseudo:
        _, undo = apply_move_hq(board, m, turn, hq_copy, rev_copy, cr_copy)
        if not is_in_check_hq(board, turn, hq_copy.get(opp)):
            legal.append(m)
        undo_move_hq(board, undo, hq_copy, rev_copy, cr_copy)
    return legal


def encode_sparse_features(
    observed_board: List[List[str]],
    turn: str,
    own_hq: Optional[List[int]],
    opp_belief_grid: Optional[List[List[float]]],
    castling_rights: Optional[dict] = None,
    own_hq_revealed: bool = False,
    opp_hq_revealed: bool = False,
) -> List[Tuple[int, float]]:
    """Encode observed Dame Cachée state into sparse (index, value) pairs."""
    feats: List[Tuple[int, float]] = []
    wk_r, wk_c = -1, -1
    bk_r, bk_c = -1, -1
    non_king_material = 0.0

    for r in range(8):
        row = observed_board[r]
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
                non_king_material += PIECE_VALUES.get(p.lower(), 0.0)

    # Plane 12 (768..831): observer's own unrevealed Hidden Queen location
    if own_hq is not None and not own_hq_revealed:
        hr, hc = own_hq
        if 0 <= hr < 8 and 0 <= hc < 8:
            feats.append((768 + hr * 8 + hc, 1.0))

    # Plane 13 (832..895): probabilistic belief over opponent's unrevealed HQ
    max_belief = 0.0
    if opp_belief_grid is not None and not opp_hq_revealed:
        for r in range(8):
            brow = opp_belief_grid[r]
            for c in range(8):
                prob = brow[c]
                if prob > 1e-4:
                    feats.append((832 + r * 8 + c, prob))
                    if prob > max_belief:
                        max_belief = prob

    # Scalars (896..906)
    if turn == "white":
        feats.append((896, 1.0))

    if castling_rights:
        if castling_rights.get("white", {}).get("kingside") is not None:
            feats.append((897, 1.0))
        if castling_rights.get("white", {}).get("queenside") is not None:
            feats.append((898, 1.0))
        if castling_rights.get("black", {}).get("kingside") is not None:
            feats.append((899, 1.0))
        if castling_rights.get("black", {}).get("queenside") is not None:
            feats.append((900, 1.0))

    if own_hq_revealed:
        feats.append((901, 1.0))
    if opp_hq_revealed:
        feats.append((902, 1.0))

    w_shield = 0.0
    if wk_r >= 6:
        for dc in (-1, 0, 1):
            if 0 <= wk_c + dc < 8 and observed_board[wk_r - 1][wk_c + dc] == "P":
                w_shield += 1.0 / 3.0
    b_shield = 0.0
    if 0 <= bk_r <= 1:
        for dc in (-1, 0, 1):
            if 0 <= bk_c + dc < 8 and observed_board[bk_r + 1][bk_c + dc] == "p":
                b_shield += 1.0 / 3.0

    if w_shield > 0.0:
        feats.append((903, w_shield))
    if b_shield > 0.0:
        feats.append((904, b_shield))

    phase = min(1.0, non_king_material / 78.0)
    if phase > 0.0:
        feats.append((905, phase))
    if max_belief > 0.0:
        feats.append((906, max_belief))

    return feats


def heuristic_eval_observed(
    observed_board: List[List[str]],
    observer_color: str,
    own_hq: Optional[List[int]],
    opp_belief_grid: Optional[List[List[float]]],
    own_hq_revealed: bool = False,
    opp_hq_revealed: bool = False,
) -> float:
    """Evaluate position in pawns from observer_color's perspective (zero-cheat).

    - Values the observer's unrevealed Hidden Queen pawn at HIDDEN_QUEEN_SELF_VALUE
      (7.6 pawns) so it is protected like a major piece.
    - Grants a small stealth bonus while own HQ remains hidden.
    - Penalizes exposed King / undefended high-value pieces near suspect enemy pawns.
    """
    is_obs_white = observer_color == "white"
    obs_sign = 1.0 if is_obs_white else -1.0

    score_white = 0.0
    wk_r, wk_c = -1, -1
    bk_r, bk_c = -1, -1
    non_king_material = 0.0

    own_hq_r = own_hq[0] if (own_hq is not None and not own_hq_revealed) else -1
    own_hq_c = own_hq[1] if (own_hq is not None and not own_hq_revealed) else -1

    for r in range(8):
        row = observed_board[r]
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

            if r == own_hq_r and c == own_hq_c and is_w == is_obs_white:
                val = HIDDEN_QUEEN_SELF_VALUE
                pos_bonus = cb_row[c] * 0.55 + 0.35  # stealth flexibility bonus
            else:
                val = PIECE_VALUES[pl]
                pos_bonus = 0.0
                if pl == "p":
                    adv = _PAWN_ADVANCE_WHITE[r] if is_w else _PAWN_ADVANCE_WHITE[7 - r]
                    pos_bonus = adv + cb_row[c] * 0.45
                elif pl in ("n", "b"):
                    pos_bonus = cb_row[c] * 1.15
                    if (is_w and r == 7) or ((not is_w) and r == 0):
                        pos_bonus -= 0.12
                elif pl == "q":
                    pos_bonus = cb_row[c] * 0.35
                elif pl == "r":
                    if (is_w and r == 1) or ((not is_w) and r == 6):
                        pos_bonus += 0.20

            total_piece = val + pos_bonus
            score_white += total_piece if is_w else -total_piece
            non_king_material += val

    if wk_r == -1:
        return -1000.0 * obs_sign
    if bk_r == -1:
        return 1000.0 * obs_sign

    if non_king_material > 24.0:
        if wk_r == 7:
            score_white += 0.25
            for dc in (-1, 0, 1):
                if 0 <= wk_c + dc < 8 and observed_board[6][wk_c + dc] == "P":
                    score_white += 0.12
        elif wk_r <= 5:
            score_white -= 0.45

        if bk_r == 0:
            score_white -= 0.25
            for dc in (-1, 0, 1):
                if 0 <= bk_c + dc < 8 and observed_board[1][bk_c + dc] == "p":
                    score_white -= 0.12
        elif bk_r >= 2:
            score_white += 0.45

    obs_score = score_white * obs_sign

    # Expected value adjustment for the opponent's unrevealed Hidden Queen
    if not opp_hq_revealed and opp_belief_grid is not None:
        obs_kr, obs_kc = (wk_r, wk_c) if is_obs_white else (bk_r, bk_c)
        # Subtract expected extra value of enemy hidden queen (~6.5 pawns above a normal pawn)
        total_belief = sum(opp_belief_grid[r][c] for r in range(8) for c in range(8))
        if total_belief > 0.0:
            obs_score -= 6.5 * min(1.0, total_belief)
            # Extra caution if high-probability enemy pawns align with our King along Queen rays
            for r in range(8):
                for c in range(8):
                    prob = opp_belief_grid[r][c]
                    if prob <= 0.08:
                        continue
                    dr = obs_kr - r
                    dc = obs_kc - c
                    if dr == 0 or dc == 0 or abs(dr) == abs(dc):
                        dist = max(abs(dr), abs(dc))
                        if dist <= 3:
                            obs_score -= prob * 0.65

    return obs_score


def _build_precalibrated_weights(seed: int = 1200) -> dict:
    """Create compact pre-calibrated weights (< 500 KB JSON) ready for immediate play."""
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

    # Gentle material priors aligned with Dame Cachée
    for pl, plane_w in (("P", 0), ("N", 1), ("B", 2), ("R", 3), ("Q", 4)):
        val = PIECE_VALUES[pl.lower()] / 12.0
        plane_b = plane_w + 6
        for sq in range(64):
            w1[plane_w * 64 + sq][0] = round(val, 4)
            w1[plane_b * 64 + sq][1] = round(val, 4)
    # Own HQ stealth neuron prior
    for sq in range(64):
        w1[768 + sq][2] = 0.45
    w2[0][0] = 0.5
    w2[1][1] = 0.5
    w2[2][2] = 0.35
    w3[0] = 0.6
    w3[1] = -0.6
    w3[2] = 0.2

    return {
        "format": "dame_cachee_mlp_v1",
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


class DameCacheeBot:
    """Inference-only Amateur (~1200 Elo) Dame Cachée engine (zero-cheat)."""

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

    def nn_forward(
        self,
        observed_board: List[List[str]],
        turn: str,
        own_hq: Optional[List[int]],
        opp_belief_grid: Optional[List[List[float]]],
        castling_rights: Optional[dict] = None,
        own_hq_revealed: bool = False,
        opp_hq_revealed: bool = False,
    ) -> float:
        """Pure-Python sparse forward pass returning tanh score in [-1, 1] (White POV)."""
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

    def evaluate_observed(
        self,
        observed_board: List[List[str]],
        bot_color: str,
        turn: str,
        own_hq: Optional[List[int]],
        opp_belief_grid: Optional[List[List[float]]],
        castling_rights: Optional[dict],
        own_hq_revealed: bool,
        opp_hq_revealed: bool,
    ) -> float:
        """Blended evaluation in pawns from bot_color's perspective (zero-cheat)."""
        h_val = heuristic_eval_observed(
            observed_board,
            bot_color,
            own_hq,
            opp_belief_grid,
            own_hq_revealed,
            opp_hq_revealed,
        )
        if abs(h_val) > 500.0:
            return h_val
        obs_sign = 1.0 if bot_color == "white" else -1.0
        nn_white = self.nn_forward(
            observed_board,
            turn,
            own_hq,
            opp_belief_grid,
            castling_rights,
            own_hq_revealed,
            opp_hq_revealed,
        )
        nn_obs = nn_white * 8.0 * obs_sign
        return (1.0 - self.nn_weight) * h_val + self.nn_weight * nn_obs

    def _move_priority(
        self,
        board: List[List[str]],
        move: dict,
        own_hq: Optional[List[int]],
        opp_belief_grid: Optional[List[List[float]]],
        ply_count: int = 0,
    ) -> float:
        sr, sc = move["from"]
        tr, tc = move["to"]
        moving = board[sr][sc]
        target = board[tr][tc]
        prio = 0.0
        if target:
            target_val = PIECE_VALUES.get(target.lower(), 0.0)
            if opp_belief_grid is not None and target.lower() == "p":
                target_val += opp_belief_grid[tr][tc] * 6.5
            moving_val = HIDDEN_QUEEN_SELF_VALUE if (own_hq == [sr, sc]) else PIECE_VALUES.get(moving.lower(), 0.0)
            prio += 10.0 * target_val - moving_val
        elif move.get("is_ep"):
            prio += 9.0
        if move.get("is_castling"):
            prio += 2.5
        if moving.lower() == "p" and (tr == 0 or tr == 7) and not move.get("hq_reveal"):
            prio += 80.0
        if move.get("hq_reveal"):
            if ply_count < EARLY_REVEAL_PLY_LIMIT:
                prio -= EARLY_REVEAL_PENALTY * 4.0
            elif not target:
                prio -= 1.2  # Prefer keeping Hidden Queen disguised unless tactical payoff justifies reveal
        if 2 <= tr <= 5 and 2 <= tc <= 5:
            prio += 0.5
        return prio

    @staticmethod
    def _top_opp_hq_hypotheses(
        opp_belief_grid: Optional[List[List[float]]],
        opp_hq_revealed: bool,
        limit: int = 3,
    ) -> List[Tuple[int, int, float]]:
        """Return at most the top 2-3 most probable opponent HQ candidate squares."""
        if opp_hq_revealed or opp_belief_grid is None:
            return []
        cands: List[Tuple[float, int, int]] = []
        for r in range(8):
            row = opp_belief_grid[r]
            for c in range(8):
                p = row[c]
                if p > 1e-4:
                    cands.append((p, r, c))
        if not cands:
            return []
        cands.sort(reverse=True)
        return [(r, c, p) for p, r, c in cands[:limit]]

    def choose_move(
        self,
        observed_board: List[List[str]],
        bot_color: str,
        own_hidden_queen: Optional[List[int]],
        own_hq_revealed: bool,
        opp_hq_revealed: bool,
        opp_belief_grid: Optional[List[List[float]]],
        en_passant_target: Optional[List[int]] = None,
        castling_rights: Optional[dict] = None,
        legal_moves: Optional[List[dict]] = None,
        max_time_ms: float = 800.0,
        deterministic: bool = False,
        ply_count: int = 0,
    ) -> Tuple[Optional[dict], str]:
        """Select a ~1200 Elo move using iterative deepening capped strictly at <= 0.8s."""
        t_start = time.perf_counter()
        capped_ms = min(float(max_time_ms), 800.0)
        deadline = t_start + (capped_ms / 1000.0)

        if legal_moves is None:
            hq_state = {
                "white": own_hidden_queen if bot_color == "white" else None,
                "black": own_hidden_queen if bot_color == "black" else None,
            }
            legal_moves = get_legal_moves_hq(
                observed_board,
                bot_color,
                hq_state,
                en_passant_target,
                castling_rights,
            )
        if not legal_moves:
            return None, "Q"
        if len(legal_moves) == 1:
            return legal_moves[0], "Q"

        opp = "black" if bot_color == "white" else "white"
        work_board = [row[:] for row in observed_board]
        hq_work = {
            "white": list(own_hidden_queen) if (bot_color == "white" and own_hidden_queen) else None,
            "black": list(own_hidden_queen) if (bot_color == "black" and own_hidden_queen) else None,
        }
        rev_work = {
            bot_color: bool(own_hq_revealed),
            opp: bool(opp_hq_revealed),
        }
        cr_work = _copy_castling_rights(castling_rights)
        top_hypotheses = self._top_opp_hq_hypotheses(opp_belief_grid, opp_hq_revealed, limit=3)

        ordered = sorted(
            legal_moves,
            key=lambda m: self._move_priority(
                work_board, m, own_hidden_queen, opp_belief_grid, ply_count=ply_count
            ),
            reverse=True,
        )

        # Iterative Deepening Depth 1: fast static + immediate mate/king-capture + early-reveal penalty
        ply1_scored: List[Tuple[float, dict]] = []
        for m in ordered:
            new_ep, undo = apply_move_hq(work_board, m, bot_color, hq_work, rev_work, cr_work, "Q")
            if undo["captured"].lower() == "k":
                undo_move_hq(work_board, undo, hq_work, rev_work, cr_work)
                return m, "Q"

            opp_in_check = is_in_check_hq(work_board, opp, hq_work.get(bot_color))
            if opp_in_check:
                opp_legal = get_legal_moves_hq(work_board, opp, hq_work, new_ep, cr_work)
                if not opp_legal:
                    undo_move_hq(work_board, undo, hq_work, rev_work, cr_work)
                    return m, "Q"

            tr, tc = m["to"]
            local_belief = opp_belief_grid
            if local_belief is not None and undo["captured"].lower() == "p" and local_belief[tr][tc] > 0.0:
                local_belief = [r[:] for r in opp_belief_grid]
                local_belief[tr][tc] = 0.0

            static_val = self.evaluate_observed(
                work_board,
                bot_color,
                opp,
                hq_work.get(bot_color),
                local_belief,
                cr_work,
                rev_work[bot_color],
                rev_work[opp],
            )
            if opp_in_check:
                static_val += 0.35
            if m.get("hq_reveal"):
                if not own_hq_revealed and ply_count < EARLY_REVEAL_PLY_LIMIT:
                    static_val -= EARLY_REVEAL_PENALTY
                elif not undo["captured"]:
                    static_val -= 0.25

            ply1_scored.append((static_val, m))
            undo_move_hq(work_board, undo, hq_work, rev_work, cr_work)
            if time.perf_counter() >= deadline and len(ply1_scored) >= 4:
                break

        ply1_scored.sort(key=lambda item: item[0], reverse=True)

        # If time budget is nearly exhausted after Depth 1, return Depth-1 best immediately
        if time.perf_counter() >= deadline:
            return ply1_scored[0][1], "Q"

        candidates = []
        for idx, item in enumerate(ply1_scored):
            if idx < 12 or item[1].get("is_capture"):
                candidates.append(item)

        # Iterative Deepening Depth 2: tactical replies + top 2-3 opponent HQ hypotheses
        scored_moves: List[Tuple[float, dict]] = []
        for base_static, m in candidates:
            if scored_moves and time.perf_counter() >= deadline:
                scored_moves.append((base_static - 0.35, m))
                continue

            new_ep, undo = apply_move_hq(work_board, m, bot_color, hq_work, rev_work, cr_work, "Q")
            opp_pseudo = get_pseudo_moves_hq(
                work_board,
                opp,
                active_hq=None,
                en_passant_target=new_ep,
                castling_rights=None,
                enemy_hq=hq_work.get(bot_color),
            )

            worst_for_us = base_static
            tactical_replies = [
                om for om in opp_pseudo
                if om.get("is_capture") or (
                    work_board[om["from"][0]][om["from"][1]].lower() == "p"
                    and om["to"][0] in (0, 7)
                )
            ]

            if tactical_replies:
                tactical_replies.sort(
                    key=lambda om: (
                        HIDDEN_QUEEN_SELF_VALUE
                        if (hq_work.get(bot_color) == om["to"] and not rev_work[bot_color])
                        else PIECE_VALUES.get(work_board[om["to"][0]][om["to"][1]].lower(), 1.0)
                    ),
                    reverse=True,
                )
                for om in tactical_replies[:10]:
                    if time.perf_counter() >= deadline:
                        break
                    _, oundo = apply_move_hq(work_board, om, opp, hq_work, rev_work, cr_work, "Q")
                    if not is_in_check_hq(work_board, opp, hq_work.get(bot_color)):
                        if oundo["captured"].lower() == "k":
                            reply_val = -1000.0
                        else:
                            reply_val = heuristic_eval_observed(
                                work_board,
                                bot_color,
                                hq_work.get(bot_color),
                                opp_belief_grid,
                                rev_work[bot_color],
                                rev_work[opp],
                            )
                            if m.get("hq_reveal") and not own_hq_revealed and ply_count < EARLY_REVEAL_PLY_LIMIT:
                                reply_val -= EARLY_REVEAL_PENALTY
                            otr, otc = om["to"]
                            attacker_val = PIECE_VALUES.get(work_board[otr][otc].lower(), 0.0)
                            if attacker_val > 0.0 and is_square_attacked_hq(work_board, otr, otc, bot_color, hq_work.get(bot_color)):
                                reply_val += attacker_val * 0.85
                        if reply_val < worst_for_us:
                            worst_for_us = reply_val
                    undo_move_hq(work_board, oundo, hq_work, rev_work, cr_work)

            # Extra safety: avoid leaving our unrevealed Hidden Queen pawn or major pieces hanging
            tr, tc = m["to"]
            is_moved_hq = hq_work.get(bot_color) == [tr, tc] and not rev_work[bot_color]
            moved_val = HIDDEN_QUEEN_SELF_VALUE if is_moved_hq else PIECE_VALUES.get(work_board[tr][tc].lower(), 0.0)
            if moved_val >= 3.0 and is_square_attacked_hq(work_board, tr, tc, opp, None):
                if not is_square_attacked_hq(work_board, tr, tc, bot_color, hq_work.get(bot_color)):
                    worst_for_us = min(worst_for_us, base_static - moved_val * 0.55)

            # Simulate only the top 2-3 most probable opponent HQ hypotheses for ray threats
            if top_hypotheses and moved_val >= 3.0:
                opp_pawn = "p" if opp == "black" else "P"
                for hr, hc, prob in top_hypotheses:
                    if (hr, hc) == (tr, tc):
                        continue
                    if work_board[hr][hc] != opp_pawn:
                        continue
                    if is_square_attacked_hq(work_board, tr, tc, opp, [hr, hc]) and not is_square_attacked_hq(work_board, tr, tc, opp, None):
                        if not is_square_attacked_hq(work_board, tr, tc, bot_color, hq_work.get(bot_color)):
                            worst_for_us -= prob * moved_val * 0.35

            undo_move_hq(work_board, undo, hq_work, rev_work, cr_work)
            scored_moves.append((worst_for_us, m))

        scored_moves.sort(key=lambda item: item[0], reverse=True)
        best_score = scored_moves[0][0]

        if deterministic or self.temperature <= 0.01:
            return scored_moves[0][1], "Q"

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


_HQ_BOT_SINGLETON: Optional[DameCacheeBot] = None


def get_dame_cachee_bot(model_path: Optional[Path] = None) -> DameCacheeBot:
    """Return a cached singleton DameCacheeBot loaded in inference mode."""
    global _HQ_BOT_SINGLETON
    if _HQ_BOT_SINGLETON is None:
        target = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        if not target.exists():
            create_precalibrated_model(target)
        _HQ_BOT_SINGLETON = DameCacheeBot(target)
    return _HQ_BOT_SINGLETON
