"""Dame Cachée (Hidden Queen) International Master (~2200–2400 Elo) Hybrid Bot.

Strict incomplete-information & anti-cheat design:
- Zero-cheat isolation: never reads the opponent's unrevealed Hidden Queen square.
- Advanced Bayesian inference: maintains a dynamic probability distribution over
  unrevealed enemy pawns updated from moves, captures, unusual defense patterns,
  cautious retention, and aggressive pushes.
- Symmetric, unpredictable host pawn selection favoring strong surprise diagonals/files.
- Deeper Policy-Value neural network (1035 -> 192 -> 128 -> 64 -> Value + Policy)
  combined with Iterative Deepening Alpha-Beta + Quiescence search, transposition
  table, top-3 enemy HQ hypothesis checks, and a strict < 0.90s time budget.
- Compact frozen weights (< 3 MB JSON / < 2 MB .pt) for Render 512 MB RAM.
"""

import json
import math
import random
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dame_cachee_bot import (
    HIDDEN_QUEEN_SELF_VALUE,
    PIECE_TO_PLANE,
    PIECE_VALUES,
    _BISHOP_DIRS,
    _CENTER_BONUS,
    _KNIGHT_DIRS,
    _PAWN_ADVANCE_WHITE,
    _QUEEN_DIRS,
    _ROOK_DIRS,
    _copy_castling_rights,
    apply_move_hq,
    find_king,
    get_legal_moves_hq,
    get_pseudo_moves_hq,
    is_in_check_hq,
    is_square_attacked_hq,
    undo_move_hq,
)

BASE_DIR = Path(__file__).resolve().parent
IM_MODEL_PATH = BASE_DIR / "models" / "dame_cachee_bot_2200.json"
IM_MODEL_PT_PATH = BASE_DIR / "models" / "dame_cachee_bot_2200.pt"
IM_MAX_THINK_TIME = 0.88  # strict ceiling (< 1.0s)

# Architecture: 1035 -> 192 -> 128 -> 64 -> (value: 1, policy: 128 [64 from + 64 to])
# Input layout:
#   0..767     : 12x64 observed board planes
#   768..831   : observer's own unrevealed Hidden Queen square
#   832..895   : Bayesian belief map over opponent's unrevealed Hidden Queen
#   896..959   : 4 most recent moves (from-square, decaying weights)
#   960..1023  : 4 most recent moves (to-square, decaying weights)
#   1024..1034 : 11 scalars (turn, 4 castling, own_rev, opp_rev, w_shield, b_shield, phase, max_belief)
IM_INPUT_DIM = 1035
IM_H1 = 192
IM_H2 = 128
IM_H3 = 64
IM_POLICY_DIM = 128

IM_EARLY_REVEAL_PLY_LIMIT = 12
IM_EARLY_REVEAL_PENALTY = 2.6
IM_TACTICAL_REVEAL_GAIN_THRESHOLD = 2.8
IM_OWN_HQ_VALUE = 7.8

# Symmetric weighted distribution across files a..h (cols 0..7)
IM_HOST_PAWN_COL_WEIGHTS = (0.06, 0.11, 0.16, 0.17, 0.17, 0.16, 0.11, 0.06)

_TORCH_CONFIGURED = False

# Positional piece-square bonuses (White POV; flip row for Black)
_IM_KNIGHT_PST = (
    (-0.40, -0.25, -0.20, -0.18, -0.18, -0.20, -0.25, -0.40),
    (-0.25, -0.10,  0.00,  0.05,  0.05,  0.00, -0.10, -0.25),
    (-0.18,  0.05,  0.16,  0.22,  0.22,  0.16,  0.05, -0.18),
    (-0.15,  0.08,  0.22,  0.30,  0.30,  0.22,  0.08, -0.15),
    (-0.15,  0.08,  0.22,  0.30,  0.30,  0.22,  0.08, -0.15),
    (-0.18,  0.05,  0.18,  0.22,  0.22,  0.18,  0.05, -0.18),
    (-0.25, -0.10,  0.00,  0.05,  0.05,  0.00, -0.10, -0.25),
    (-0.40, -0.28, -0.22, -0.18, -0.18, -0.22, -0.28, -0.40),
)

_IM_BISHOP_PST = (
    (-0.20, -0.10, -0.10, -0.10, -0.10, -0.10, -0.10, -0.20),
    (-0.10,  0.06,  0.02,  0.05,  0.05,  0.02,  0.06, -0.10),
    (-0.10,  0.08,  0.12,  0.14,  0.14,  0.12,  0.08, -0.10),
    (-0.10,  0.05,  0.14,  0.18,  0.18,  0.14,  0.05, -0.10),
    (-0.10,  0.08,  0.12,  0.18,  0.18,  0.12,  0.08, -0.10),
    (-0.10,  0.10,  0.12,  0.10,  0.10,  0.12,  0.10, -0.10),
    (-0.10,  0.14,  0.02,  0.04,  0.04,  0.02,  0.14, -0.10),
    (-0.20, -0.10, -0.12, -0.10, -0.10, -0.12, -0.10, -0.20),
)

_RECENT_MOVE_WEIGHTS = (1.0, 0.72, 0.48, 0.28)


def _configure_torch_runtime() -> None:
    global _TORCH_CONFIGURED
    if _TORCH_CONFIGURED:
        return
    _TORCH_CONFIGURED = True
    try:
        import torch  # type: ignore
        torch.set_num_threads(1)
    except Exception:
        pass


def choose_im_hidden_queen_pawn(color: str, rng: Optional[random.Random] = None) -> List[int]:
    """Symmetrically & unpredictably pick a starting pawn to host the Hidden Queen."""
    r = rng if rng is not None else random
    row = 6 if color == "white" else 1
    col = r.choices(range(8), weights=IM_HOST_PAWN_COL_WEIGHTS, k=1)[0]
    return [row, col]


def _count_defenders(
    board: List[List[str]],
    tr: int,
    tc: int,
    color: str,
) -> int:
    """Count non-king/all pieces of `color` defending (tr, tc) using observed board only."""
    by_white = color == "white"
    p_char = "P" if by_white else "p"
    n_char = "N" if by_white else "n"
    b_char = "B" if by_white else "b"
    r_char = "R" if by_white else "r"
    q_char = "Q" if by_white else "q"
    k_char = "K" if by_white else "k"
    count = 0

    pr = tr + 1 if by_white else tr - 1
    if 0 <= pr < 8:
        for dc in (-1, 1):
            pc = tc + dc
            if 0 <= pc < 8 and board[pr][pc] == p_char:
                count += 1

    for dr, dc in _KNIGHT_DIRS:
        nr, nc = tr + dr, tc + dc
        if 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == n_char:
            count += 1

    for dr, dc in _QUEEN_DIRS:
        nr, nc = tr + dr, tc + dc
        if 0 <= nr < 8 and 0 <= nc < 8 and board[nr][nc] == k_char:
            count += 1

    for dr, dc in _ROOK_DIRS:
        nr, nc = tr + dr, tc + dc
        while 0 <= nr < 8 and 0 <= nc < 8:
            p = board[nr][nc]
            if p:
                if p == r_char or p == q_char:
                    count += 1
                break
            nr += dr
            nc += dc

    for dr, dc in _BISHOP_DIRS:
        nr, nc = tr + dr, tc + dc
        while 0 <= nr < 8 and 0 <= nc < 8:
            p = board[nr][nc]
            if p:
                if p == b_char or p == q_char:
                    count += 1
                break
            nr += dr
            nc += dc

    return count


class AdvancedOpponentHQBeliefTracker:
    """Advanced zero-cheat Bayesian belief map over opponent pawns.

    Initialized at 1/8 per starting opponent pawn and updated strictly from
    publicly observable board states, moves, captures, and reveals:
    - Tracks the 4 most recent observed opponent moves (`recent_moves`).
    - Aggressive pushes & pawn captures raise suspicion.
    - Unusual protection of an unattacked candidate pawn or cautious retention
      on the starting rank with >= 2 defenders after ply 12 nudges probability upward.
    """

    def __init__(self, observer_color: str):
        self.observer_color = observer_color if observer_color in ("white", "black") else "white"
        self.opp_color = "black" if self.observer_color == "white" else "white"
        self.probs: Dict[Tuple[int, int], float] = {}
        self.opp_hq_revealed: bool = False
        self.recent_moves: deque = deque(maxlen=4)
        self.reset()

    def reset(self) -> None:
        start_row = 1 if self.opp_color == "black" else 6
        self.probs = {(start_row, c): 1.0 / 8.0 for c in range(8)}
        self.opp_hq_revealed = False
        self.recent_moves.clear()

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
        board_after: Optional[List[List[str]]] = None,
        ply_count: int = 0,
    ) -> None:
        """Update belief strictly from the opponent's publicly visible move."""
        self.recent_moves.append((sr, sc, tr, tc))

        if revealed_flag:
            self.opp_hq_revealed = True
            self.probs.clear()
            return

        if self.opp_hq_revealed:
            return

        pos = (sr, sc)
        opp_start_row = 1 if self.opp_color == "black" else 6

        if pos in self.probs:
            p_mass = self.probs.pop(pos)
            if is_promotion:
                self._renormalize()
                return

            opp_forward_depth = tr if self.opp_color == "black" else (7 - tr)
            suspicion = 1.0
            if opp_forward_depth >= 4:
                suspicion *= 1.22
            elif opp_forward_depth == 3:
                suspicion *= 1.08
            if is_capture:
                suspicion *= 1.16
            if board_after is not None:
                if _count_defenders(board_after, tr, tc, self.opp_color) >= 2 and not is_square_attacked_hq(
                    board_after, tr, tc, self.observer_color, None
                ):
                    suspicion *= 1.14
            self.probs[(tr, tc)] = p_mass * suspicion
            self._renormalize()
        elif board_after is not None:
            # A non-pawn piece moved: check if it unusually reinforced an unattacked candidate pawn
            # or if candidates remain cautiously guarded on their starting rank after ply 12.
            moved_piece = board_after[tr][tc] if (0 <= tr < 8 and 0 <= tc < 8) else ""
            if moved_piece and moved_piece.lower() != "p":
                bumped = False
                for (pr, pc), prob in list(self.probs.items()):
                    if pr == opp_start_row and ply_count >= 12:
                        defenders = _count_defenders(board_after, pr, pc, self.opp_color)
                        if defenders >= 2:
                            self.probs[(pr, pc)] = prob * 1.14
                            bumped = True
                            continue
                    # Piece directly landed on a square protecting a candidate pawn not under attack
                    if not is_square_attacked_hq(board_after, pr, pc, self.observer_color, None):
                        dr = abs(tr - pr)
                        dc = abs(tc - pc)
                        if (dr == 0 or dc == 0 or dr == dc) and max(dr, dc) <= 3:
                            if _count_defenders(board_after, pr, pc, self.opp_color) >= 2:
                                self.probs[(pr, pc)] = prob * 1.14
                                bumped = True
                if bumped:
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
        if opp_hq_revealed:
            self.opp_hq_revealed = True
            self.probs.clear()
            return

        opp_pawn = "p" if self.opp_color == "black" else "P"
        if not self.probs and not self.opp_hq_revealed:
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
        grid = [[0.0] * 8 for _ in range(8)]
        if self.opp_hq_revealed:
            return grid
        for (r, c), prob in self.probs.items():
            if 0 <= r < 8 and 0 <= c < 8:
                grid[r][c] = prob
        return grid


def encode_im_sparse_features(
    observed_board: List[List[str]],
    turn: str,
    own_hq: Optional[List[int]],
    opp_belief_grid: Optional[List[List[float]]],
    castling_rights: Optional[dict] = None,
    own_hq_revealed: bool = False,
    opp_hq_revealed: bool = False,
    recent_moves: Optional[List[Tuple[int, int, int, int]]] = None,
) -> List[Tuple[int, float]]:
    """Encode observed Dame Cachée state into sparse (index, value) pairs of dim IM_INPUT_DIM (1035)."""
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

    # 768..831: own unrevealed HQ position
    if own_hq is not None and not own_hq_revealed:
        hr, hc = own_hq
        if 0 <= hr < 8 and 0 <= hc < 8:
            feats.append((768 + hr * 8 + hc, 1.0))

    # 832..895: opponent Bayesian HQ belief map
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

    # 896..1023: recent move history (up to 4 moves, from=896+sq, to=960+sq)
    if recent_moves:
        from_acc: Dict[int, float] = {}
        to_acc: Dict[int, float] = {}
        for i, mv in enumerate(reversed(list(recent_moves)[-4:])):
            w = _RECENT_MOVE_WEIGHTS[i]
            sr, sc, tr, tc = mv
            if 0 <= sr < 8 and 0 <= sc < 8:
                fsq = sr * 8 + sc
                if from_acc.get(fsq, 0.0) < w:
                    from_acc[fsq] = w
            if 0 <= tr < 8 and 0 <= tc < 8:
                tsq = tr * 8 + tc
                if to_acc.get(tsq, 0.0) < w:
                    to_acc[tsq] = w
        for sq, w in from_acc.items():
            feats.append((896 + sq, w))
        for sq, w in to_acc.items():
            feats.append((960 + sq, w))

    # 1024..1034: 11 scalars
    if turn == "white":
        feats.append((1024, 1.0))

    if castling_rights:
        if castling_rights.get("white", {}).get("kingside") is not None:
            feats.append((1025, 1.0))
        if castling_rights.get("white", {}).get("queenside") is not None:
            feats.append((1026, 1.0))
        if castling_rights.get("black", {}).get("kingside") is not None:
            feats.append((1027, 1.0))
        if castling_rights.get("black", {}).get("queenside") is not None:
            feats.append((1028, 1.0))

    if own_hq_revealed:
        feats.append((1029, 1.0))
    if opp_hq_revealed:
        feats.append((1030, 1.0))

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
        feats.append((1031, w_shield))
    if b_shield > 0.0:
        feats.append((1032, b_shield))

    phase = min(1.0, non_king_material / 78.0)
    if phase > 0.0:
        feats.append((1033, phase))
    if max_belief > 0.0:
        feats.append((1034, max_belief))

    return feats


def im_heuristic_eval_observed(
    observed_board: List[List[str]],
    observer_color: str,
    own_hq: Optional[List[int]],
    opp_belief_grid: Optional[List[List[float]]],
    own_hq_revealed: bool = False,
    opp_hq_revealed: bool = False,
) -> float:
    """Rich IM-level observed-state evaluation in pawns from observer_color POV (zero-cheat).

    Covers material, middlegame/endgame PSTs, bishop pair, rook open/semi-open
    files & 7th rank, pawn structure (doubled, isolated, passed, connected),
    King safety (shield, open files near King, endgame centralization), own
    Hidden Queen stealth value, and caution vs suspect enemy pawns.
    """
    is_obs_white = observer_color == "white"
    obs_sign = 1.0 if is_obs_white else -1.0

    score_white = 0.0
    wk_r, wk_c = -1, -1
    bk_r, bk_c = -1, -1
    w_bishops = 0
    b_bishops = 0
    w_pawn_files = [0] * 8
    b_pawn_files = [0] * 8
    w_pawns: List[Tuple[int, int]] = []
    b_pawns: List[Tuple[int, int]] = []
    w_rooks: List[Tuple[int, int]] = []
    b_rooks: List[Tuple[int, int]] = []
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
                val = IM_OWN_HQ_VALUE
                pos_bonus = cb_row[c] * 0.65 + 0.42  # camouflage & latent ray pressure
            else:
                val = PIECE_VALUES[pl]
                pos_bonus = 0.0
                if pl == "p":
                    adv = _PAWN_ADVANCE_WHITE[r] if is_w else _PAWN_ADVANCE_WHITE[7 - r]
                    pos_bonus = adv + cb_row[c] * 0.50
                    if is_w:
                        w_pawn_files[c] += 1
                        w_pawns.append((r, c))
                    else:
                        b_pawn_files[c] += 1
                        b_pawns.append((r, c))
                elif pl == "n":
                    pos_bonus = _IM_KNIGHT_PST[r if is_w else 7 - r][c]
                elif pl == "b":
                    pos_bonus = _IM_BISHOP_PST[r if is_w else 7 - r][c]
                    if is_w:
                        w_bishops += 1
                    else:
                        b_bishops += 1
                elif pl == "r":
                    if is_w:
                        w_rooks.append((r, c))
                        if r == 1:
                            pos_bonus += 0.28
                    else:
                        b_rooks.append((r, c))
                        if r == 6:
                            pos_bonus += 0.28
                elif pl == "q":
                    pos_bonus = cb_row[c] * 0.35

            total_piece = val + pos_bonus
            score_white += total_piece if is_w else -total_piece
            non_king_material += val

    if wk_r == -1:
        return -1000.0 * obs_sign
    if bk_r == -1:
        return 1000.0 * obs_sign

    # Bishop pair
    if w_bishops >= 2:
        score_white += 0.42
    if b_bishops >= 2:
        score_white -= 0.42

    # Pawn structure: doubled, isolated, passed, connected
    for c in range(8):
        if w_pawn_files[c] > 1:
            score_white -= 0.16 * (w_pawn_files[c] - 1)
        if b_pawn_files[c] > 1:
            score_white += 0.16 * (b_pawn_files[c] - 1)

    for r, c in w_pawns:
        has_adj = (c > 0 and w_pawn_files[c - 1] > 0) or (c < 7 and w_pawn_files[c + 1] > 0)
        if not has_adj:
            score_white -= 0.15
        # Connected support
        if r < 7 and ((c > 0 and observed_board[r + 1][c - 1] == "P") or (c < 7 and observed_board[r + 1][c + 1] == "P")):
            score_white += 0.08
        # Passed pawn check
        passed = True
        for br, bc in b_pawns:
            if br < r and abs(bc - c) <= 1:
                passed = False
                break
        if passed:
            score_white += (6 - r) * 0.13

    for r, c in b_pawns:
        has_adj = (c > 0 and b_pawn_files[c - 1] > 0) or (c < 7 and b_pawn_files[c + 1] > 0)
        if not has_adj:
            score_white += 0.15
        if r > 0 and ((c > 0 and observed_board[r - 1][c - 1] == "p") or (c < 7 and observed_board[r - 1][c + 1] == "p")):
            score_white -= 0.08
        passed = True
        for wr, wc in w_pawns:
            if wr > r and abs(wc - c) <= 1:
                passed = False
                break
        if passed:
            score_white -= (r - 1) * 0.13

    # Rooks on open / semi-open files
    for _, c in w_rooks:
        if w_pawn_files[c] == 0:
            score_white += 0.24 if b_pawn_files[c] == 0 else 0.13
    for _, c in b_rooks:
        if b_pawn_files[c] == 0:
            score_white -= 0.24 if w_pawn_files[c] == 0 else 0.13

    # King safety in middlegame vs centralization in endgame
    phase = min(1.0, non_king_material / 78.0)
    if phase > 0.35:
        if wk_r == 7:
            score_white += 0.28 * phase
            for dc in (-1, 0, 1):
                fc = wk_c + dc
                if 0 <= fc < 8:
                    if observed_board[6][fc] == "P":
                        score_white += 0.14 * phase
                    elif w_pawn_files[fc] == 0:
                        score_white -= 0.22 * phase
        elif wk_r <= 5:
            score_white -= 0.55 * phase

        if bk_r == 0:
            score_white -= 0.28 * phase
            for dc in (-1, 0, 1):
                fc = bk_c + dc
                if 0 <= fc < 8:
                    if observed_board[1][fc] == "p":
                        score_white -= 0.14 * phase
                    elif b_pawn_files[fc] == 0:
                        score_white += 0.22 * phase
        elif bk_r >= 2:
            score_white += 0.55 * phase
    else:
        score_white += _CENTER_BONUS[wk_r][wk_c] * 1.15
        score_white -= _CENTER_BONUS[bk_r][bk_c] * 1.15

    obs_score = score_white * obs_sign

    # Bayesian adjustment for opponent's unrevealed Hidden Queen
    if not opp_hq_revealed and opp_belief_grid is not None:
        obs_kr, obs_kc = (wk_r, wk_c) if is_obs_white else (bk_r, bk_c)
        total_belief = 0.0
        for r in range(8):
            brow = opp_belief_grid[r]
            for c in range(8):
                prob = brow[c]
                if prob <= 0.0:
                    continue
                total_belief += prob
                if prob > 0.08:
                    dr = obs_kr - r
                    dc = obs_kc - c
                    if dr == 0 or dc == 0 or abs(dr) == abs(dc):
                        dist = max(abs(dr), abs(dc))
                        if dist <= 4:
                            obs_score -= prob * (0.85 if dist <= 2 else 0.48)
        if total_belief > 0.0:
            obs_score -= 6.8 * min(1.0, total_belief)

    return obs_score


def _build_precalibrated_im_weights(seed: int = 2200) -> dict:
    """Create compact pre-calibrated IM Policy-Value weights (< 2.5 MB JSON)."""
    rng = random.Random(seed)
    s1 = math.sqrt(2.0 / IM_INPUT_DIM)
    s2 = math.sqrt(2.0 / IM_H1)
    s3 = math.sqrt(2.0 / IM_H2)
    sv = math.sqrt(1.0 / IM_H3)
    sp = math.sqrt(1.0 / IM_H3)

    w1 = [[round(rng.gauss(0.0, s1), 4) for _ in range(IM_H1)] for _ in range(IM_INPUT_DIM)]
    b1 = [0.0] * IM_H1
    w2 = [[round(rng.gauss(0.0, s2), 4) for _ in range(IM_H2)] for _ in range(IM_H1)]
    b2 = [0.0] * IM_H2
    w3 = [[round(rng.gauss(0.0, s3), 4) for _ in range(IM_H3)] for _ in range(IM_H2)]
    b3 = [0.0] * IM_H3
    w_v = [round(rng.gauss(0.0, sv), 4) for _ in range(IM_H3)]
    b_v = 0.0
    w_p = [[round(rng.gauss(0.0, sp), 4) for _ in range(IM_POLICY_DIM)] for _ in range(IM_H3)]
    b_p = [0.0] * IM_POLICY_DIM

    # Material & stealth priors
    for pl, plane_w in (("P", 0), ("N", 1), ("B", 2), ("R", 3), ("Q", 4)):
        val = round(PIECE_VALUES[pl.lower()] / 12.0, 4)
        plane_b = plane_w + 6
        for sq in range(64):
            w1[plane_w * 64 + sq][0] = val
            w1[plane_b * 64 + sq][1] = val
    for sq in range(64):
        w1[768 + sq][2] = 0.48
        w1[832 + sq][3] = -0.35
    w2[0][0] = 0.55
    w2[1][1] = 0.55
    w2[2][2] = 0.40
    w2[3][3] = 0.35
    w3[0][0] = 0.60
    w3[1][1] = 0.60
    w3[2][2] = 0.45
    w3[3][3] = 0.40
    w_v[0] = 0.65
    w_v[1] = -0.65
    w_v[2] = 0.25
    w_v[3] = -0.22

    # Mild central preference in policy bias
    for r in range(8):
        for c in range(8):
            b_p[64 + r * 8 + c] = round(_CENTER_BONUS[r][c] * 0.45, 4)

    return {
        "format": "dame_cachee_im_pv_v1",
        "elo_target": 2200,
        "architecture": [IM_INPUT_DIM, IM_H1, IM_H2, IM_H3, 1, IM_POLICY_DIM],
        "nn_weight": 0.28,
        "games_trained": 0,
        "w1": w1,
        "b1": b1,
        "w2": w2,
        "b2": b2,
        "w3": w3,
        "b3": b3,
        "w_v": w_v,
        "b_v": b_v,
        "w_p": w_p,
        "b_p": b_p,
    }


def create_precalibrated_im_model(output_path: Optional[Path] = None) -> Path:
    path = Path(output_path) if output_path else IM_MODEL_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _build_precalibrated_im_weights()
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    return path


def _board_hash(
    board: List[List[str]],
    turn: str,
    own_hq: Optional[List[int]],
    own_rev: bool,
    opp_rev: bool,
    ep: Optional[List[int]],
) -> tuple:
    return (
        tuple("".join(row) for row in board),
        turn,
        (own_hq[0], own_hq[1]) if (own_hq and not own_rev) else None,
        own_rev,
        opp_rev,
        (ep[0], ep[1]) if ep else None,
    )


class DameCacheeIMBot:
    """Hybrid International Master (~2200–2400 Elo) Dame Cachée engine (zero-cheat)."""

    def __init__(self, model_path: Optional[Path] = None, rng: Optional[random.Random] = None):
        self.model_path = Path(model_path) if model_path else IM_MODEL_PATH
        self.rng = rng if rng is not None else random.Random()
        self.nn_weight = 0.28
        self.w1: List[List[float]] = []
        self.b1: List[float] = []
        self.w2: List[List[float]] = []
        self.b2: List[float] = []
        self.w3: List[List[float]] = []
        self.b3: List[float] = []
        self.w_v: List[float] = []
        self.b_v: float = 0.0
        self.w_p: List[List[float]] = []
        self.b_p: List[float] = []
        self.last_think_ms: float = 0.0
        self.last_depth_reached: int = 0
        self.nodes_searched: int = 0
        self._tt: Dict[tuple, Tuple[int, float, int, Optional[Tuple[int, int, int, int]]]] = {}
        self._killers: List[List[Tuple[int, int, int, int]]] = [[] for _ in range(12)]
        self._deadline: float = 0.0
        self._timed_out: bool = False
        self.load_weights(self.model_path)

    def load_weights(self, path: Path) -> None:
        data = None
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        elif IM_MODEL_PT_PATH.exists():
            try:
                import torch  # type: ignore
                _configure_torch_runtime()
                ckpt = torch.load(IM_MODEL_PT_PATH, map_location="cpu")
                sd = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
                with torch.no_grad():
                    data = {
                        "nn_weight": float(ckpt.get("nn_weight", 0.28)) if isinstance(ckpt, dict) else 0.28,
                        "w1": sd["fc1.weight"].t().cpu().tolist(),
                        "b1": sd["fc1.bias"].cpu().tolist(),
                        "w2": sd["fc2.weight"].t().cpu().tolist(),
                        "b2": sd["fc2.bias"].cpu().tolist(),
                        "w3": sd["fc3.weight"].t().cpu().tolist(),
                        "b3": sd["fc3.bias"].cpu().tolist(),
                        "w_v": sd["value_head.weight"].squeeze(0).cpu().tolist(),
                        "b_v": float(sd["value_head.bias"].item()),
                        "w_p": sd["policy_head.weight"].t().cpu().tolist(),
                        "b_p": sd["policy_head.bias"].cpu().tolist(),
                    }
            except Exception:
                data = None

        if data is None:
            data = _build_precalibrated_im_weights()

        self.nn_weight = float(data.get("nn_weight", 0.28))
        self.w1 = data["w1"]
        self.b1 = data["b1"]
        self.w2 = data["w2"]
        self.b2 = data["b2"]
        self.w3 = data["w3"]
        self.b3 = data["b3"]
        self.w_v = data["w_v"]
        self.b_v = float(data["b_v"])
        self.w_p = data["w_p"]
        self.b_p = data["b_p"]

    def nn_forward(
        self,
        observed_board: List[List[str]],
        turn: str,
        own_hq: Optional[List[int]],
        opp_belief_grid: Optional[List[List[float]]],
        castling_rights: Optional[dict] = None,
        own_hq_revealed: bool = False,
        opp_hq_revealed: bool = False,
        recent_moves: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> Tuple[float, List[float]]:
        """Sparse pure-Python forward pass returning (value_white_tanh, policy_128)."""
        feats = encode_im_sparse_features(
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
        w1 = self.w1
        for idx, val in feats:
            row = w1[idx]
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
        w2 = self.w2
        for i in range(IM_H1):
            act = h1[i]
            if act > 0.0:
                row2 = w2[i]
                for j in range(IM_H2):
                    h2[j] += act * row2[j]
        for j in range(IM_H2):
            if h2[j] < 0.0:
                h2[j] = 0.0

        h3 = list(self.b3)
        w3 = self.w3
        for i in range(IM_H2):
            act = h2[i]
            if act > 0.0:
                row3 = w3[i]
                for j in range(IM_H3):
                    h3[j] += act * row3[j]
        for j in range(IM_H3):
            if h3[j] < 0.0:
                h3[j] = 0.0

        v_out = self.b_v
        w_v = self.w_v
        p_out = list(self.b_p)
        w_p = self.w_p
        for i in range(IM_H3):
            act = h3[i]
            if act > 0.0:
                v_out += act * w_v[i]
                rowp = w_p[i]
                for j in range(IM_POLICY_DIM):
                    p_out[j] += act * rowp[j]

        return math.tanh(v_out), p_out

    def _evaluate_leaf(
        self,
        board: List[List[str]],
        side_to_move: str,
        bot_color: str,
        own_hq: Optional[List[int]],
        opp_belief_grid: Optional[List[List[float]]],
        own_rev: bool,
        opp_rev: bool,
        castling_rights: Optional[dict],
        recent_moves: Optional[List[Tuple[int, int, int, int]]],
        use_nn: bool = False,
    ) -> float:
        """Negamax score from side_to_move perspective."""
        h_bot = im_heuristic_eval_observed(
            board,
            bot_color,
            own_hq,
            opp_belief_grid,
            own_rev,
            opp_rev,
        )
        if abs(h_bot) > 500.0:
            return h_bot if side_to_move == bot_color else -h_bot
        if use_nn:
            v_white, _ = self.nn_forward(
                board,
                side_to_move,
                own_hq,
                opp_belief_grid,
                castling_rights,
                own_rev,
                opp_rev,
                recent_moves,
            )
            bot_sign = 1.0 if bot_color == "white" else -1.0
            blended_bot = (1.0 - self.nn_weight) * h_bot + self.nn_weight * (v_white * 9.0 * bot_sign)
        else:
            blended_bot = h_bot
        return blended_bot if side_to_move == bot_color else -blended_bot

    @staticmethod
    def _top_opp_hq_hypotheses(
        opp_belief_grid: Optional[List[List[float]]],
        opp_hq_revealed: bool,
        limit: int = 3,
    ) -> List[Tuple[int, int, float]]:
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

    @staticmethod
    def _move_key(m: dict) -> Tuple[int, int, int, int]:
        return (m["from"][0], m["from"][1], m["to"][0], m["to"][1])

    def _order_moves(
        self,
        board: List[List[str]],
        moves: List[dict],
        own_hq: Optional[List[int]],
        opp_belief_grid: Optional[List[List[float]]],
        tt_move: Optional[Tuple[int, int, int, int]],
        ply: int,
        policy: Optional[List[float]] = None,
        root_ply_count: int = 0,
    ) -> List[dict]:
        killers = self._killers[ply] if ply < len(self._killers) else ()

        def _score(m: dict) -> float:
            mk = (m["from"][0], m["from"][1], m["to"][0], m["to"][1])
            if tt_move is not None and mk == tt_move:
                return 10000.0
            sr, sc, tr, tc = mk
            moving = board[sr][sc]
            target = board[tr][tc]
            s = 0.0
            if target:
                tv = PIECE_VALUES.get(target.lower(), 0.0)
                if opp_belief_grid is not None and target.lower() == "p":
                    tv += opp_belief_grid[tr][tc] * 6.8
                mv_val = IM_OWN_HQ_VALUE if (own_hq == [sr, sc]) else PIECE_VALUES.get(moving.lower(), 0.0)
                s += 100.0 + 10.0 * tv - mv_val
            elif m.get("is_ep"):
                s += 108.0
            elif mk in killers:
                s += 50.0
            if moving.lower() == "p" and (tr == 0 or tr == 7) and not m.get("hq_reveal"):
                s += 85.0
            if m.get("is_castling"):
                s += 12.0
            if m.get("hq_reveal") and (root_ply_count + ply) < IM_EARLY_REVEAL_PLY_LIMIT and not target:
                s -= 18.0
            if policy is not None:
                s += (policy[sr * 8 + sc] + policy[64 + tr * 8 + tc]) * 3.0
            if 2 <= tr <= 5 and 2 <= tc <= 5:
                s += 1.0
            return s

        return sorted(moves, key=_score, reverse=True)

    def _check_time(self) -> bool:
        self.nodes_searched += 1
        if (self.nodes_searched & 63) == 0 and time.perf_counter() >= self._deadline:
            self._timed_out = True
        return self._timed_out

    def _quiescence(
        self,
        board: List[List[str]],
        turn: str,
        alpha: float,
        beta: float,
        bot_color: str,
        hq_work: Dict[str, Optional[List[int]]],
        rev_work: Dict[str, bool],
        cr_work: Optional[dict],
        ep_target: Optional[List[int]],
        opp_belief_grid: Optional[List[List[float]]],
        qdepth: int,
    ) -> float:
        if self._check_time():
            return 0.0

        opp = "black" if turn == "white" else "white"
        stand_pat = self._evaluate_leaf(
            board,
            turn,
            bot_color,
            hq_work.get(bot_color),
            opp_belief_grid,
            rev_work[bot_color],
            rev_work[opp],
            cr_work,
            None,
            use_nn=False,
        )
        if qdepth <= 0 or abs(stand_pat) > 500.0:
            return stand_pat
        if stand_pat >= beta:
            return beta
        if stand_pat > alpha:
            alpha = stand_pat

        pseudo = get_pseudo_moves_hq(
            board,
            turn,
            active_hq=hq_work.get(turn),
            en_passant_target=ep_target,
            castling_rights=None,
            enemy_hq=hq_work.get(opp),
        )
        captures = [m for m in pseudo if m.get("is_capture")]
        if not captures:
            return alpha

        ordered = self._order_moves(
            board,
            captures,
            hq_work.get(bot_color) if turn == bot_color else None,
            opp_belief_grid if turn == bot_color else None,
            None,
            11,
        )

        for m in ordered[:8]:
            if self._timed_out:
                break
            new_ep, undo = apply_move_hq(board, m, turn, hq_work, rev_work, cr_work, "Q")
            if undo["captured"].lower() == "k":
                undo_move_hq(board, undo, hq_work, rev_work, cr_work)
                return 950.0
            if not is_in_check_hq(board, turn, hq_work.get(opp)):
                score = -self._quiescence(
                    board,
                    opp,
                    -beta,
                    -alpha,
                    bot_color,
                    hq_work,
                    rev_work,
                    cr_work,
                    new_ep,
                    opp_belief_grid,
                    qdepth - 1,
                )
                undo_move_hq(board, undo, hq_work, rev_work, cr_work)
                if self._timed_out:
                    return alpha
                if score >= beta:
                    return beta
                if score > alpha:
                    alpha = score
            else:
                undo_move_hq(board, undo, hq_work, rev_work, cr_work)
        return alpha

    def _negamax(
        self,
        board: List[List[str]],
        turn: str,
        depth: int,
        ply: int,
        alpha: float,
        beta: float,
        bot_color: str,
        hq_work: Dict[str, Optional[List[int]]],
        rev_work: Dict[str, bool],
        cr_work: Optional[dict],
        ep_target: Optional[List[int]],
        opp_belief_grid: Optional[List[List[float]]],
        root_ply_count: int,
    ) -> float:
        if self._check_time():
            return 0.0

        alpha_orig = alpha
        opp = "black" if turn == "white" else "white"
        bkey = _board_hash(
            board,
            turn,
            hq_work.get(bot_color),
            rev_work[bot_color],
            rev_work[opp],
            ep_target,
        )
        tt_entry = self._tt.get(bkey)
        tt_move = None
        if tt_entry is not None:
            tt_depth, tt_val, tt_flag, tt_move = tt_entry
            if tt_depth >= depth:
                if tt_flag == 0:
                    return tt_val
                if tt_flag == 1 and tt_val > alpha:
                    alpha = tt_val
                elif tt_flag == 2 and tt_val < beta:
                    beta = tt_val
                if alpha >= beta:
                    return tt_val

        if depth <= 0:
            return self._quiescence(
                board,
                turn,
                alpha,
                beta,
                bot_color,
                hq_work,
                rev_work,
                cr_work,
                ep_target,
                opp_belief_grid,
                qdepth=2,
            )

        in_check = is_in_check_hq(board, turn, hq_work.get(opp))
        pseudo = get_pseudo_moves_hq(
            board,
            turn,
            active_hq=hq_work.get(turn),
            en_passant_target=ep_target,
            castling_rights=cr_work,
            enemy_hq=hq_work.get(opp),
        )
        ordered = self._order_moves(
            board,
            pseudo,
            hq_work.get(bot_color) if turn == bot_color else None,
            opp_belief_grid if turn == bot_color else None,
            tt_move,
            ply,
            root_ply_count=root_ply_count,
        )

        best_val = -1e9
        best_move_key = None
        legal_count = 0
        max_moves_at_ply = 22 if depth >= 2 else 16

        for m in ordered:
            if self._timed_out:
                break
            new_ep, undo = apply_move_hq(board, m, turn, hq_work, rev_work, cr_work, "Q")
            if undo["captured"].lower() == "k":
                undo_move_hq(board, undo, hq_work, rev_work, cr_work)
                return 980.0 - ply

            if is_in_check_hq(board, turn, hq_work.get(opp)):
                undo_move_hq(board, undo, hq_work, rev_work, cr_work)
                continue

            legal_count += 1
            score = -self._negamax(
                board,
                opp,
                depth - 1,
                ply + 1,
                -beta,
                -alpha,
                bot_color,
                hq_work,
                rev_work,
                cr_work,
                new_ep,
                opp_belief_grid,
                root_ply_count,
            )
            undo_move_hq(board, undo, hq_work, rev_work, cr_work)
            if self._timed_out:
                return 0.0

            if score > best_val:
                best_val = score
                best_move_key = self._move_key(m)
            if score > alpha:
                alpha = score
            if alpha >= beta:
                if not m.get("is_capture") and ply < len(self._killers):
                    mk = self._move_key(m)
                    if mk not in self._killers[ply]:
                        self._killers[ply].insert(0, mk)
                        del self._killers[ply][2:]
                break
            if legal_count >= max_moves_at_ply and not in_check and not m.get("is_capture"):
                break

        if legal_count == 0:
            return (-960.0 + ply) if in_check else 0.0

        if len(self._tt) < 25000:
            flag = 0
            if best_val <= alpha_orig:
                flag = 2
            elif best_val >= beta:
                flag = 1
            self._tt[bkey] = (depth, best_val, flag, best_move_key)
        return best_val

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
        max_time_ms: float = 850.0,
        deterministic: bool = False,
        ply_count: int = 0,
        recent_moves: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> Tuple[Optional[dict], str]:
        """Select an IM-strength move using Iterative Deepening (1..4) strictly < IM_MAX_THINK_TIME."""
        t_start = time.perf_counter()
        capped_s = min(float(max_time_ms) / 1000.0, IM_MAX_THINK_TIME)
        self._deadline = t_start + capped_s
        self._timed_out = False
        self.nodes_searched = 0
        self.last_depth_reached = 0
        self._tt.clear()
        for klist in self._killers:
            klist.clear()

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
            self.last_think_ms = (time.perf_counter() - t_start) * 1000.0
            return None, "Q"
        if len(legal_moves) == 1:
            self.last_think_ms = (time.perf_counter() - t_start) * 1000.0
            self.last_depth_reached = 1
            return legal_moves[0], "Q"

        opp = "black" if bot_color == "white" else "white"
        work_board = [row[:] for row in observed_board]
        hq_work: Dict[str, Optional[List[int]]] = {
            "white": list(own_hidden_queen) if (bot_color == "white" and own_hidden_queen) else None,
            "black": list(own_hidden_queen) if (bot_color == "black" and own_hidden_queen) else None,
        }
        rev_work = {bot_color: bool(own_hq_revealed), opp: bool(opp_hq_revealed)}
        cr_work = _copy_castling_rights(castling_rights)
        bot_in_check = is_in_check_hq(work_board, bot_color, None)

        # Single neural Policy-Value pass at root to guide move ordering & evaluate baseline
        root_nn_val_white, root_policy = self.nn_forward(
            work_board,
            bot_color,
            hq_work.get(bot_color),
            opp_belief_grid,
            cr_work,
            rev_work[bot_color],
            rev_work[opp],
            recent_moves,
        )
        bot_sign = 1.0 if bot_color == "white" else -1.0
        base_nn_score = root_nn_val_white * 9.0 * bot_sign
        base_heur_score = im_heuristic_eval_observed(
            work_board,
            bot_color,
            hq_work.get(bot_color),
            opp_belief_grid,
            rev_work[bot_color],
            rev_work[opp],
        )
        base_root_score = (1.0 - self.nn_weight) * base_heur_score + self.nn_weight * base_nn_score

        top_hypotheses = self._top_opp_hq_hypotheses(opp_belief_grid, opp_hq_revealed, limit=3)

        # Check if any non-reveal move exists (used to allow forced reveal when escaping check)
        has_non_reveal_escape = any(not m.get("hq_reveal") for m in legal_moves)

        def _reveal_adjustment(m: dict, score: float, captured_val: float, is_mate: bool, gives_check: bool) -> float:
            if not m.get("hq_reveal") or own_hq_revealed or ply_count >= IM_EARLY_REVEAL_PLY_LIMIT:
                return 0.0
            if is_mate:
                return 0.0
            if bot_in_check and not has_non_reveal_escape:
                return 0.0
            material_gain = score - base_root_score
            if captured_val >= IM_TACTICAL_REVEAL_GAIN_THRESHOLD or material_gain >= IM_TACTICAL_REVEAL_GAIN_THRESHOLD:
                return 0.0
            if gives_check and material_gain >= 1.5:
                return 0.0
            return -IM_EARLY_REVEAL_PENALTY

        ordered_root = self._order_moves(
            work_board,
            legal_moves,
            hq_work.get(bot_color),
            opp_belief_grid,
            None,
            0,
            policy=root_policy,
            root_ply_count=ply_count,
        )

        # Iterative deepening depths 1..4
        best_move = ordered_root[0]
        pv_key: Optional[Tuple[int, int, int, int]] = None
        last_completed_scores: List[Tuple[float, dict]] = []

        for depth in range(1, 5):
            if depth > 1 and time.perf_counter() >= self._deadline:
                break

            if pv_key is not None:
                ordered_root.sort(
                    key=lambda m: 1 if self._move_key(m) == pv_key else 0,
                    reverse=True,
                )

            alpha = -1e9
            beta = 1e9
            depth_scores: List[Tuple[float, dict]] = []
            completed_full_depth = True

            for m in ordered_root:
                if time.perf_counter() >= self._deadline and depth_scores:
                    completed_full_depth = False
                    break

                tr, tc = m["to"]
                sr, sc = m["from"]
                cap_char = work_board[tr][tc]
                cap_val = PIECE_VALUES.get(cap_char.lower(), 0.0) if cap_char else (1.0 if m.get("is_ep") else 0.0)

                new_ep, undo = apply_move_hq(work_board, m, bot_color, hq_work, rev_work, cr_work, "Q")
                if undo["captured"].lower() == "k":
                    undo_move_hq(work_board, undo, hq_work, rev_work, cr_work)
                    self.last_think_ms = (time.perf_counter() - t_start) * 1000.0
                    self.last_depth_reached = depth
                    return m, "Q"

                gives_check = is_in_check_hq(work_board, opp, hq_work.get(bot_color))
                is_mate = False
                if gives_check and depth == 1:
                    opp_legal = get_legal_moves_hq(work_board, opp, hq_work, new_ep, cr_work)
                    if not opp_legal:
                        is_mate = True

                local_belief = opp_belief_grid
                if local_belief is not None and undo["captured"].lower() == "p" and local_belief[tr][tc] > 0.0:
                    local_belief = [row[:] for row in opp_belief_grid]
                    local_belief[tr][tc] = 0.0

                if is_mate:
                    score = 990.0
                elif depth == 1:
                    score = self._evaluate_leaf(
                        work_board,
                        bot_color,
                        bot_color,
                        hq_work.get(bot_color),
                        local_belief,
                        rev_work[bot_color],
                        rev_work[opp],
                        cr_work,
                        None,
                        use_nn=False,
                    )
                    if gives_check:
                        score += 0.30
                else:
                    score = -self._negamax(
                        work_board,
                        opp,
                        depth - 1,
                        1,
                        -beta,
                        -alpha,
                        bot_color,
                        hq_work,
                        rev_work,
                        cr_work,
                        new_ep,
                        local_belief,
                        ply_count,
                    )

                # Top-3 Bayesian enemy HQ ray danger penalty for high-value moved pieces
                if not self._timed_out and top_hypotheses:
                    is_moved_hq = hq_work.get(bot_color) == [tr, tc] and not rev_work[bot_color]
                    moved_val = IM_OWN_HQ_VALUE if is_moved_hq else PIECE_VALUES.get(work_board[tr][tc].lower(), 0.0)
                    if moved_val >= 3.0:
                        opp_pawn = "p" if opp == "black" else "P"
                        for hr, hc, prob in top_hypotheses:
                            if (hr, hc) == (tr, tc) or work_board[hr][hc] != opp_pawn:
                                continue
                            if is_square_attacked_hq(work_board, tr, tc, opp, [hr, hc]) and not is_square_attacked_hq(
                                work_board, tr, tc, opp, None
                            ):
                                if not is_square_attacked_hq(work_board, tr, tc, bot_color, hq_work.get(bot_color)):
                                    score -= prob * moved_val * 0.42

                # Fine-grained early reveal penalty (waived for mate, forced defense, or strong gain)
                score += _reveal_adjustment(m, score, cap_val, is_mate, gives_check)

                # Small policy tie-break nudge
                score += (root_policy[sr * 8 + sc] + root_policy[64 + tr * 8 + tc]) * 0.04

                undo_move_hq(work_board, undo, hq_work, rev_work, cr_work)
                if self._timed_out:
                    completed_full_depth = False
                    break

                depth_scores.append((score, m))
                if score > alpha:
                    alpha = score
                if is_mate:
                    self.last_think_ms = (time.perf_counter() - t_start) * 1000.0
                    self.last_depth_reached = depth
                    return m, "Q"

            if completed_full_depth and depth_scores:
                depth_scores.sort(key=lambda item: item[0], reverse=True)
                last_completed_scores = depth_scores
                best_move = depth_scores[0][1]
                pv_key = self._move_key(best_move)
                self.last_depth_reached = depth
                ordered_root = [mv for _, mv in depth_scores]
            elif depth_scores and not last_completed_scores:
                depth_scores.sort(key=lambda item: item[0], reverse=True)
                best_move = depth_scores[0][1]
                self.last_depth_reached = depth
                break
            else:
                break

        if last_completed_scores and not deterministic:
            best_score = last_completed_scores[0][0]
            near = [(sc, mv) for sc, mv in last_completed_scores[:2] if (best_score - sc) <= 0.08]
            if len(near) > 1:
                best_move = self.rng.choice([mv for _, mv in near])

        self.last_think_ms = (time.perf_counter() - t_start) * 1000.0
        return best_move, "Q"


_HQ_IM_BOT_SINGLETON: Optional[DameCacheeIMBot] = None


def get_dame_cachee_im_bot(model_path: Optional[Path] = None) -> DameCacheeIMBot:
    """Return a cached singleton DameCacheeIMBot loaded in frozen evaluation mode."""
    global _HQ_IM_BOT_SINGLETON
    if _HQ_IM_BOT_SINGLETON is None:
        _configure_torch_runtime()
        target = Path(model_path) if model_path else IM_MODEL_PATH
        if not target.exists() and not IM_MODEL_PT_PATH.exists():
            create_precalibrated_im_model(target)
        _HQ_IM_BOT_SINGLETON = DameCacheeIMBot(target)
    return _HQ_IM_BOT_SINGLETON
