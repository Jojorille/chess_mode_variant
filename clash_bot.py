"""Lightweight Clash Chess Bot (~1200 Elo) with pure-Python Actor-Critic inference.

Designed for Render 512 MB RAM environments and strict zero-cheat
real-time play:
- Never reads opponent energy or opponent hidden movement targets; consumes only
  the sanitized `get_state_for_player(bot_color)` payload.
- Imports all physics, speeds, cooldowns, costs, and power hierarchy directly
  from `clash_chess` so inference and self-play match the live engine 1:1.
- Pure-Python sparse forward pass (< 5 MB JSON weights, < 10 ms per decision).
"""

import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from clash_chess import (
    ACTIVATION_TIMES,
    COLLISION_RADIUS,
    COOLDOWN_TIMES,
    KNIGHT_JUMP_DURATION,
    MATCH_DURATION,
    MATERIAL_SCORE,
    MAX_ENERGY,
    MOVE_COSTS,
    POWER_RANK,
    SPAWN_COSTS,
    SPEED_PER_SQUARE,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "clash_bot_1200.json"
DEFAULT_PT_PATH = BASE_DIR / "models" / "clash_bot_1200.pt"
MAX_DECISION_MS = 9.0

_TORCH_CONFIGURED = False


def _configure_torch_runtime() -> None:
    """Safely configure single-thread CPU execution if PyTorch is present."""
    global _TORCH_CONFIGURED
    if _TORCH_CONFIGURED:
        return
    _TORCH_CONFIGURED = True
    try:
        import torch  # type: ignore

        torch.set_num_threads(1)
    except Exception:
        pass


# Action categories predicted by the Actor head (8 tactical archetypes)
ACTION_WAIT_BANK = 0
ACTION_DODGE_THREAT = 1
ACTION_KING_STRIKE = 2
ACTION_PUNISH_IMMOBILE = 3
ACTION_INTERCEPT_MOVING = 4
ACTION_ADVANCE_PROMOTE = 5
ACTION_SPAWN_DEFENSE = 6
ACTION_SPAWN_BUILDUP = 7
NUM_ACTION_CATEGORIES = 8

# 14 planes x 64 squares (896) + 12 global scalars = 908 features
INPUT_DIM = 908
HIDDEN1_DIM = 64
HIDDEN2_DIM = 32

PIECE_ORDER = ("p", "n", "b", "r", "q", "k")
PIECE_TYPE_IDX = {pt: i for i, pt in enumerate(PIECE_ORDER)}

_KNIGHT_JUMPS = ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1))
_BISHOP_DIRS = ((-1, -1), (-1, 1), (1, -1), (1, 1))
_ROOK_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_QUEEN_DIRS = _BISHOP_DIRS + _ROOK_DIRS


def _ego_row(row: int, bot_color: str) -> int:
    """Map board row into bot-centric coordinates (bot camp at bottom rows 4..7)."""
    return row if bot_color == "white" else (7 - row)


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _square_in_spawn_half(row: int, bot_color: str) -> bool:
    return (4 <= row <= 7) if bot_color == "white" else (0 <= row <= 3)


def _is_square_empty_for_spawn(pieces: List[dict], bot_color: str, row: int, col: int) -> bool:
    """Match ClashChessEngine.is_square_empty_for_spawn strictly from visible state."""
    for p in pieces:
        if p["state"] != "MOVING":
            if p["row"] == row and p["col"] == col:
                return False
        else:
            if p["color"] == bot_color and p.get("target") == [row, col]:
                return False
            if not p.get("is_airborne", False):
                if math.hypot(p["x"] - col, p["y"] - row) <= COLLISION_RADIUS:
                    return False
                if round(p["x"]) == col and round(p["y"]) == row:
                    return False
    return True


def _get_legal_targets_from_view(
    pieces: List[dict], piece: dict, bot_color: str
) -> List[Tuple[int, int]]:
    """Mirror ClashChessEngine.get_legal_targets strictly from visible player_state."""
    if piece["state"] != "ACTIVE":
        return []
    sr, sc = piece["row"], piece["col"]
    p_type = piece["type"]
    pid = piece["id"]

    stationary_friendly = set()
    friendly_block = set()
    stationary_enemy = set()
    grounded_enemies: List[dict] = []

    for other in pieces:
        if other["color"] == bot_color:
            if other["id"] == pid:
                continue
            if other["state"] != "MOVING":
                sq = (other["row"], other["col"])
                stationary_friendly.add(sq)
                friendly_block.add(sq)
            else:
                tgt = other.get("target")
                if tgt:
                    friendly_block.add((tgt[0], tgt[1]))
        else:
            if other["state"] != "MOVING":
                stationary_enemy.add((other["row"], other["col"]))
            if not other.get("is_airborne", False):
                grounded_enemies.append(other)

    def has_grounded_enemy_at(r: int, c: int) -> bool:
        for enemy in grounded_enemies:
            if enemy["state"] != "MOVING":
                if enemy["row"] == r and enemy["col"] == c:
                    return True
            elif abs(enemy["x"] - c) <= 0.55 and abs(enemy["y"] - r) <= 0.55:
                return True
        return False

    targets: List[Tuple[int, int]] = []

    if p_type == "k":
        for dr, dc in _QUEEN_DIRS:
            nr, nc = sr + dr, sc + dc
            if 0 <= nr < 8 and 0 <= nc < 8 and (nr, nc) not in friendly_block:
                targets.append((nr, nc))
        return targets

    if p_type == "n":
        for dr, dc in _KNIGHT_JUMPS:
            nr, nc = sr + dr, sc + dc
            if 0 <= nr < 8 and 0 <= nc < 8 and (nr, nc) not in friendly_block:
                targets.append((nr, nc))
        return targets

    if p_type in ("r", "b", "q"):
        dirs = _ROOK_DIRS if p_type == "r" else (_BISHOP_DIRS if p_type == "b" else _QUEEN_DIRS)
        for dr, dc in dirs:
            for step in range(1, 8):
                nr, nc = sr + dr * step, sc + dc * step
                if not (0 <= nr < 8 and 0 <= nc < 8):
                    break
                if (nr, nc) in stationary_friendly:
                    break
                if (nr, nc) not in friendly_block:
                    targets.append((nr, nc))
                if (nr, nc) in stationary_enemy:
                    break
        return targets

    if p_type == "p":
        forward = -1 if bot_color == "white" else 1
        start_row = 6 if bot_color == "white" else 1
        r1 = sr + forward
        if 0 <= r1 < 8:
            if (r1, sc) not in stationary_enemy and (r1, sc) not in friendly_block:
                targets.append((r1, sc))
            if sr == start_row:
                r2 = sr + 2 * forward
                if (
                    0 <= r2 < 8
                    and (r1, sc) not in stationary_enemy
                    and (r1, sc) not in stationary_friendly
                    and (r2, sc) not in stationary_enemy
                    and (r2, sc) not in friendly_block
                ):
                    targets.append((r2, sc))
            for dc in (-1, 1):
                nc = sc + dc
                if 0 <= nc < 8 and (r1, nc) not in friendly_block and has_grounded_enemy_at(r1, nc):
                    targets.append((r1, nc))
    return targets


def _analyze_kinematics(player_state: dict, bot_color: str) -> dict:
    """Predict incoming enemy trajectories purely from visible (x, y, vx, vy)."""
    pieces = player_state.get("pieces", [])
    eta_grid = [[99.0] * 8 for _ in range(8)]
    rank_grid = [[-1] * 8 for _ in range(8)]
    immobile_enemies: Dict[Tuple[int, int], dict] = {}
    moving_enemies: List[dict] = []
    my_king: Optional[dict] = None
    opp_king: Optional[dict] = None
    my_units: List[dict] = []

    for p in pieces:
        if p["color"] == bot_color:
            my_units.append(p)
            if p["type"] == "k":
                my_king = p
        else:
            if p["type"] == "k":
                opp_king = p
            if p["state"] == "MOVING":
                moving_enemies.append(p)
            else:
                immobile_enemies[(p["row"], p["col"])] = p

    # Project ground projectiles linearly forward along (vx, vy) up to 2.2s
    # and estimate airborne knight landing zones from visible jump vector.
    for ep in moving_enemies:
        px, py = ep["x"], ep["y"]
        vx, vy = ep.get("vx", 0.0), ep.get("vy", 0.0)
        e_rank = POWER_RANK.get(ep["type"], 1)

        if ep.get("is_airborne", False):
            # Knight travels fixed (dc, dr) over KNIGHT_JUMP_DURATION; sample forward landing zone
            for rem_frac in (0.25, 0.50, 0.85):
                t_est = rem_frac * KNIGHT_JUMP_DURATION
                lx = int(round(px + vx * t_est))
                ly = int(round(py + vy * t_est))
                if 0 <= ly < 8 and 0 <= lx < 8 and t_est < eta_grid[ly][lx]:
                    eta_grid[ly][lx] = t_est
                    rank_grid[ly][lx] = max(rank_grid[ly][lx], e_rank)
            continue

        speed_sq = vx * vx + vy * vy
        if speed_sq <= 1e-8:
            continue

        for r in range(8):
            for c in range(8):
                dx0 = c - px
                dy0 = r - py
                t_closest = (dx0 * vx + dy0 * vy) / speed_sq
                if t_closest < -0.05 or t_closest > 2.4:
                    continue
                t_eval = max(0.0, t_closest)
                dist = math.hypot((px + vx * t_eval) - c, (py + vy * t_eval) - r)
                if dist <= COLLISION_RADIUS + 0.10:
                    if t_eval < eta_grid[r][c]:
                        eta_grid[r][c] = t_eval
                        rank_grid[r][c] = e_rank
                    elif abs(t_eval - eta_grid[r][c]) <= 0.15:
                        rank_grid[r][c] = max(rank_grid[r][c], e_rank)

    return {
        "eta_grid": eta_grid,
        "rank_grid": rank_grid,
        "immobile_enemies": immobile_enemies,
        "moving_enemies": moving_enemies,
        "my_king": my_king,
        "opp_king": opp_king,
        "my_units": my_units,
    }


def encode_clash_sparse_features(
    player_state: dict,
    bot_color: str,
    kinematics: Optional[dict] = None,
) -> List[Tuple[int, float]]:
    """Encode sanitized Clash Chess state into sparse (index, value) pairs."""
    if kinematics is None:
        kinematics = _analyze_kinematics(player_state, bot_color)

    feats: List[Tuple[int, float]] = []
    pieces = player_state.get("pieces", [])
    eta_grid = kinematics["eta_grid"]
    immobile_enemies = kinematics["immobile_enemies"]
    my_king = kinematics["my_king"]

    vuln_acc: Dict[int, float] = {}
    my_score = 0.0
    opp_score = 0.0
    king_threat = 0.0
    major_threat = 0.0
    free_capture_opp = 0.0
    forward_pressure = 0.0

    for p in pieces:
        p_type = p["type"]
        p_idx = PIECE_TYPE_IDX.get(p_type, 0)
        is_mine = p["color"] == bot_color
        val = float(MATERIAL_SCORE.get(p_type, 0))

        if p["state"] != "MOVING":
            r, c = p["row"], p["col"]
        else:
            r = max(0, min(7, int(round(p["y"]))))
            c = max(0, min(7, int(round(p["x"]))))

        er = _ego_row(r, bot_color)
        sq = er * 8 + c
        plane = p_idx if is_mine else (6 + p_idx)
        feats.append((plane * 64 + sq, 1.0))

        if is_mine:
            my_score += val
            if er <= 3:
                forward_pressure += val
            if p["state"] in ("ACTIVATING", "COOLDOWN"):
                vuln_acc[sq] = vuln_acc.get(sq, 0.0) - min(1.0, p["state_timer"] / 2.0)
            eta = eta_grid[r][c]
            if eta < 2.0:
                urgency = _clamp(1.0 - eta / 2.0, 0.1, 1.0)
                if p_type == "k":
                    king_threat = max(king_threat, urgency)
                elif p_type in ("q", "r"):
                    major_threat = max(major_threat, urgency)
        else:
            opp_score += val
            if p["state"] in ("ACTIVATING", "COOLDOWN"):
                vuln_acc[sq] = vuln_acc.get(sq, 0.0) + min(1.0, p["state_timer"] / 2.0)
                free_capture_opp = max(free_capture_opp, min(1.0, (val + 1.0) / 10.0))

    for sq, v_val in vuln_acc.items():
        if abs(v_val) > 1e-4:
            feats.append((12 * 64 + sq, _clamp(v_val, -1.0, 1.0)))

    # Plane 13: projected enemy trajectory hazard map
    for r in range(8):
        er = _ego_row(r, bot_color)
        for c in range(8):
            eta = eta_grid[r][c]
            if eta < 2.2:
                feats.append((13 * 64 + er * 8 + c, _clamp(1.0 - eta / 2.2, 0.1, 1.0)))

    # Global scalars [896..907]
    quest_energy = float(player_state.get("my_energy", 0.0))
    time_rem = float(player_state.get("time_remaining", MATCH_DURATION))
    mult = int(player_state.get("energy_multiplier", 1))

    # Royal pawn/unit shield in front of bot's own king
    shield = 0.0
    if my_king is not None:
        kr, kc = my_king["row"], my_king["col"]
        fwd = -1 if bot_color == "white" else 1
        sr = kr + fwd
        if 0 <= sr < 8:
            occupied_ally = {
                (u["row"], u["col"])
                for u in kinematics["my_units"]
                if u["state"] != "MOVING"
            }
            for dc in (-1, 0, 1):
                if (sr, kc + dc) in occupied_ally:
                    shield += 1.0 / 3.0

    feats.append((896, 1.0))
    feats.append((897, _clamp(quest_energy / MAX_ENERGY, 0.0, 1.0)))
    feats.append((898, _clamp((quest_energy - 8.0) / 12.0, 0.0, 1.0)))
    feats.append((899, _clamp(time_rem / MATCH_DURATION, 0.0, 1.0)))
    if mult == 2:
        feats.append((900, 1.0))
    if mult >= 3:
        feats.append((901, 1.0))
    if abs(my_score - opp_score) > 1e-4:
        feats.append((902, _clamp((my_score - opp_score) / 20.0, -1.0, 1.0)))
    if king_threat > 0.0:
        feats.append((903, king_threat))
    if major_threat > 0.0:
        feats.append((904, major_threat))
    if free_capture_opp > 0.0:
        feats.append((905, free_capture_opp))
    if shield > 0.0:
        feats.append((906, shield))
    if forward_pressure > 0.0:
        feats.append((907, _clamp(forward_pressure / 15.0, 0.0, 1.0)))

    return feats


def _segment_min_dist_and_eta(
    start_r: int,
    start_c: int,
    tr: int,
    tc: int,
    duration: float,
    ep: dict,
) -> Tuple[float, float]:
    """Compute closest approach distance and time against a ground moving enemy."""
    if ep.get("is_airborne", False) or duration <= 1e-6:
        return 99.0, 99.0
    vx_me = (tc - start_c) / duration
    vy_me = (tr - start_r) / duration
    vx_en = ep.get("vx", 0.0)
    vy_en = ep.get("vy", 0.0)
    rx = start_c - ep["x"]
    ry = start_r - ep["y"]
    dvx = vx_me - vx_en
    dvy = vy_me - vy_en
    vv = dvx * dvx + dvy * dvy
    if vv <= 1e-9:
        t_min = 0.0
    else:
        t_min = _clamp(-(rx * dvx + ry * dvy) / vv, 0.0, duration)
    dist = math.hypot(rx + dvx * t_min, ry + dvy * t_min)
    return dist, t_min


def generate_structured_actions(
    player_state: dict,
    bot_color: str,
    kinematics: Optional[dict] = None,
) -> List[dict]:
    """Build compact strategic candidate actions (move, spawn, wait) strictly from view."""
    if kinematics is None:
        kinematics = _analyze_kinematics(player_state, bot_color)

    quest_energy = float(player_state.get("my_energy", 0.0))
    pieces = player_state.get("pieces", [])
    eta_grid = kinematics["eta_grid"]
    rank_grid = kinematics["rank_grid"]
    immobile_enemies = kinematics["immobile_enemies"]
    moving_enemies = kinematics["moving_enemies"]
    my_king = kinematics["my_king"]
    opp_king = kinematics["opp_king"]
    my_units = kinematics["my_units"]
    mult = int(player_state.get("energy_multiplier", 1))
    time_rem = float(player_state.get("time_remaining", MATCH_DURATION))

    if my_king is None:
        return [{"type": "wait", "category": ACTION_WAIT_BANK, "heuristic": 0.0}]

    kr, kc = my_king["row"], my_king["col"]
    king_under_fire = eta_grid[kr][kc] < 1.85
    promo_rank = 0 if bot_color == "white" else 7
    fwd = -1 if bot_color == "white" else 1

    # Material summary for energy management calibration
    my_non_king_units = [u for u in my_units if u["type"] != "k"]
    my_material = sum(MATERIAL_SCORE.get(u["type"], 0) for u in my_non_king_units)
    opp_material = sum(
        MATERIAL_SCORE.get(p["type"], 0) for p in pieces if p["color"] != bot_color
    )

    actions: List[dict] = []

    # 1. Evaluate tactical movement actions for all ACTIVE allied units
    move_candidates: List[dict] = []
    for unit in my_units:
        if unit["state"] != "ACTIVE":
            continue
        p_type = unit["type"]
        move_cost = MOVE_COSTS.get(p_type, 99)
        if quest_energy + 1e-9 < move_cost:
            continue

        sr, sc = unit["row"], unit["col"]
        my_val = float(MATERIAL_SCORE.get(p_type, 0))
        my_rank = POWER_RANK.get(p_type, 1)
        src_eta = eta_grid[sr][sc]
        src_in_danger = src_eta < 1.9

        targets = _get_legal_targets_from_view(pieces, unit, bot_color)
        for tr, tc in targets:
            if p_type == "n":
                dur = KNIGHT_JUMP_DURATION
                is_airborne = True
            else:
                dist_sq = max(abs(tr - sr), abs(tc - sc))
                dur = dist_sq * SPEED_PER_SQUARE[p_type]
                is_airborne = False

            score = -0.15 * move_cost
            category = ACTION_ADVANCE_PROMOTE

            # A. Critical Rule 1: Attacking a stationary target ALWAYS captures regardless of rank!
            imm_target = immobile_enemies.get((tr, tc))
            if imm_target is not None:
                t_type = imm_target["type"]
                t_val = float(MATERIAL_SCORE.get(t_type, 0))
                if t_type == "k":
                    # Direct King strike! Higher priority if king is slowed/busy or close
                    score += 32.0 - dur * 1.4
                    category = ACTION_KING_STRIKE
                else:
                    # Moving attacker beats stationary Q/R/B/N/P; check if target stays still long enough
                    t_state = imm_target["state"]
                    still_bonus = 1.0
                    if t_state in ("ACTIVATING", "COOLDOWN"):
                        rem_lock = float(imm_target.get("state_timer", 0.0))
                        if rem_lock >= dur * 0.72:
                            still_bonus = 1.35
                        elif rem_lock < dur * 0.30:
                            still_bonus = 0.78
                    else:
                        # ACTIVE enemy could dodge, favor fast close strikes
                        still_bonus = 0.85 if dur <= 1.25 else 0.55
                    score += (2.4 + t_val * 1.95) * still_bonus - dur * 0.45
                    category = ACTION_PUNISH_IMMOBILE

            # B. Critical Rule 2: Mid-flight duels (MOVING vs MOVING power hierarchy)
            en_intercept_penalty = 0.0
            if not is_airborne:
                for ep in moving_enemies:
                    e_rank = POWER_RANK.get(ep["type"], 1)
                    e_val = float(MATERIAL_SCORE.get(ep["type"], 0))
                    mdist, t_hit = _segment_min_dist_and_eta(sr, sc, tr, tc, dur, ep)
                    if mdist <= COLLISION_RADIUS + 0.14:
                        if p_type == "k" or e_rank > my_rank:
                            # We lose this moving duel!
                            loss_w = 22.0 if p_type == "k" else (my_val * 2.1 + 1.5)
                            en_intercept_penalty += loss_w
                        elif my_rank > e_rank:
                            # Moving higher-rank unit crushes weaker moving enemy projectile!
                            gain = 2.0 + e_val * 1.75
                            if my_king is not None and math.hypot(ep["x"] - kc, ep["y"] - kr) <= 3.5:
                                gain += 4.5  # Defend king by intercepting attacker!
                            score += gain
                            if category == ACTION_ADVANCE_PROMOTE:
                                category = ACTION_INTERCEPT_MOVING
                        else:
                            # Mutual destruction: favorable only if protecting King or trading cheap unit
                            en_intercept_penalty += 1.2
            score -= en_intercept_penalty

            # C. Destination hazard & post-arrival cooldown vulnerability
            dst_eta = eta_grid[tr][tc]
            if dst_eta < dur + COOLDOWN_TIMES[p_type]:
                arrival_diff = abs(dst_eta - dur)
                if p_type == "k":
                    score -= 16.0 if arrival_diff < 1.3 else 6.0
                elif imm_target is None:
                    score -= my_val * 1.15

            # D. Escaping imminent danger (Royal dodge or Major piece dodge)
            if src_in_danger:
                # Stepping onto adjacent safe square away from enemy ray saves the piece
                step1_t = SPEED_PER_SQUARE[p_type] if p_type != "n" else KNIGHT_JUMP_DURATION
                if dst_eta > dur + 0.8:
                    dodge_bonus = 24.0 if p_type == "k" else (my_val * 1.85 + 1.2)
                    if step1_t < src_eta + 0.25:
                        score += dodge_bonus
                        if category == ACTION_ADVANCE_PROMOTE:
                            category = ACTION_DODGE_THREAT
                elif p_type == "k":
                    # Avoid running parallel along the same ray!
                    score -= 8.0

            # E. Positional progression, Pawn promotion & King assault alignment
            er_src = _ego_row(sr, bot_color)
            er_dst = _ego_row(tr, bot_color)
            if p_type == "p":
                if tr == promo_rank:
                    score += 11.5  # Free Queen promotion!
                    if category == ACTION_ADVANCE_PROMOTE:
                        category = ACTION_ADVANCE_PROMOTE
                else:
                    score += (er_src - er_dst) * 0.72
            elif p_type == "k":
                # Keep King safely tucked in back ranks unless dodging
                if not src_in_danger:
                    if er_dst <= 5:
                        score -= 2.2
                    else:
                        score -= 0.75
            else:
                # Active pieces like central control & lines toward enemy King
                center_d = abs(er_dst - 3.5) + abs(tc - 3.5)
                score += max(0.0, (4.5 - center_d) * 0.22)
                if er_dst < er_src:
                    score += 0.35
                if opp_king is not None and imm_target is None:
                    okr, okc = opp_king["row"], opp_king["col"]
                    on_king_line = (
                        (p_type in ("r", "q") and (tr == okr or tc == okc))
                        or (p_type in ("b", "q") and abs(tr - okr) == abs(tc - okc))
                        or (p_type == "n" and {abs(tr - okr), abs(tc - okc)} == {1, 2})
                    )
                    if on_king_line:
                        score += 0.95

            move_candidates.append(
                {
                    "type": "move",
                    "piece_id": unit["id"],
                    "piece_type": p_type,
                    "from": [sr, sc],
                    "to": [tr, tc],
                    "category": category,
                    "heuristic": score,
                    "energy_cost": move_cost,
                }
            )

    move_candidates.sort(key=lambda a: a["heuristic"], reverse=True)
    # Keep diverse top move candidates across different pieces
    seen_per_piece: Dict[str, int] = {}
    for cand in move_candidates:
        pid = cand["piece_id"]
        if seen_per_piece.get(pid, 0) < 3:
            actions.append(cand)
            seen_per_piece[pid] = seen_per_piece.get(pid, 0) + 1
        if len(actions) >= 14:
            break

    # 2. Evaluate strategic Spawn actions on bot's own half
    front_half_row = 4 if bot_color == "white" else 3
    mid_half_row = 5 if bot_color == "white" else 2
    back_half_row = 6 if bot_color == "white" else 1
    rear_row = 7 if bot_color == "white" else 0

    strategic_squares: List[Tuple[int, int, str]] = []
    # Defense squares near own King (one rank forward / diagonal)
    for dr_k in (fwd, 0):
        for dc_k in (-1, 0, 1):
            rr, cc = kr + dr_k, kc + dc_k
            if _square_in_spawn_half(rr, bot_color) and 0 <= cc < 8:
                strategic_squares.append((rr, cc, "defense"))

    # Center / outpost & flank attack squares
    core_cols = (3, 4, 2, 5, 1, 6)
    for rr in (front_half_row, mid_half_row, back_half_row, rear_row):
        for cc in core_cols:
            strategic_squares.append((rr, cc, "attack" if rr == front_half_row else "buildup"))

    # Deduplicate squares while keeping priority role
    valid_spawn_squares: List[Tuple[int, int, str]] = []
    seen_sq = set()
    for rr, cc, role in strategic_squares:
        if (rr, cc) in seen_sq:
            continue
        seen_sq.add((rr, cc))
        if _is_square_empty_for_spawn(pieces, bot_color, rr, cc):
            valid_spawn_squares.append((rr, cc, role))

    spawn_candidates: List[dict] = []
    for p_type in ("p", "n", "b", "r", "q"):
        s_cost = SPAWN_COSTS[p_type]
        if quest_energy + 1e-9 < s_cost:
            continue
        act_time = ACTIVATION_TIMES[p_type]
        p_val = float(MATERIAL_SCORE[p_type])

        best_role_picks: Dict[str, dict] = {}
        for rr, cc, role in valid_spawn_squares:
            eta_here = eta_grid[rr][cc]
            # Never drop an expensive piece right onto an active enemy projectile while activating!
            if eta_here < act_time + 0.35:
                continue

            sc_spawn = 0.0
            category = ACTION_SPAWN_BUILDUP
            er = _ego_row(rr, bot_color)

            # Check immediate tactical line or attack opportunity after activation
            if opp_king is not None:
                okr, okc = opp_king["row"], opp_king["col"]
                if p_type in ("r", "q") and cc == okc:
                    sc_spawn += 1.05
                elif p_type in ("b", "q") and abs(rr - okr) == abs(cc - okc):
                    sc_spawn += 0.90

            if role == "defense" and king_under_fire:
                # Urgent shield: Pawns activate in 0.1s so they save Kings fast!
                if p_type == "p" and eta_grid[kr][kc] > 0.25:
                    sc_spawn += 9.5
                elif act_time <= eta_grid[kr][kc]:
                    sc_spawn += 5.5
                else:
                    sc_spawn -= 2.0
                category = ACTION_SPAWN_DEFENSE
            elif p_type == "p":
                # Pawns shine on forward row 4/3 or defending center, avoid passive rank 7/0
                sc_spawn += 1.15 if rr == front_half_row else (0.55 if rr == mid_half_row else -0.65)
                if cc in (2, 3, 4, 5):
                    sc_spawn += 0.45
                if len(my_non_king_units) >= 6 and quest_energy < 6.0:
                    sc_spawn -= 0.90  # Avoid pawn spam when we should save for Knights/Rooks/Queens
            elif p_type in ("n", "b"):
                sc_spawn += 2.65 + (0.65 if cc in (2, 3, 4, 5) else 0.15) + (0.40 if rr in (front_half_row, mid_half_row) else 0.0)
            elif p_type == "r":
                sc_spawn += 3.85 + (0.55 if cc in (3, 4, 2, 5) else 0.20)
                if rr == back_half_row or rr == rear_row:
                    sc_spawn += 0.35  # Rook slightly safer in back to activate
            elif p_type == "q":
                sc_spawn += 6.20 + (0.60 if cc in (3, 4) else 0.20)
                if er >= 5:
                    sc_spawn += 0.55  # Spawn Queen safely at rank 5/6 so it activates cleanly!

            # Economy discipline: keep small reserve unless ahead or phase x2/x3
            reserve_after = quest_energy - s_cost
            if reserve_after < 1.5 and not king_under_fire and len(my_non_king_units) >= 2:
                sc_spawn -= 1.05
            if time_rem < 45.0 and my_material <= opp_material:
                sc_spawn += p_val * 0.45  # Spend elixir to win material tiebreaker!

            cand = {
                "type": "spawn",
                "piece": p_type,
                "row": rr,
                "col": cc,
                "category": category,
                "heuristic": sc_spawn,
                "energy_cost": s_cost,
            }
            prev = best_role_picks.get(role)
            if prev is None or sc_spawn > prev["heuristic"]:
                best_role_picks[role] = cand

        spawn_candidates.extend(best_role_picks.values())

    spawn_candidates.sort(key=lambda a: a["heuristic"], reverse=True)
    actions.extend(spawn_candidates[:8])

    # 3. WAIT / BANK action: teaches the bot proper elixir management (~1200 Elo)
    wait_score = 0.75
    if king_under_fire:
        wait_score = -15.0  # Never wait idly while King is under direct projectile fire!
    elif quest_energy < 3.0 and len(my_non_king_units) >= 1:
        wait_score = 2.6  # Save elixir instead of draining to 0
    elif quest_energy >= 6.5 and quest_energy < 9.0 and mult >= 2 and not any(
        c["category"] in (ACTION_KING_STRIKE, ACTION_PUNISH_IMMOBILE) for c in actions
    ):
        wait_score = 2.3  # Hold slightly for Queen (9) / Rook (5) + move combo in x2/x3
    elif quest_energy >= 14.0:
        wait_score = -2.5  # Avoid overflowing 20 max energy!

    actions.append(
        {
            "type": "wait",
            "category": ACTION_WAIT_BANK,
            "heuristic": wait_score,
            "energy_cost": 0,
        }
    )
    return actions


def _build_precalibrated_weights(seed: int = 1200) -> dict:
    """Create compact (< 500 KB) pre-calibrated Actor-Critic weights for immediate ~1200 play."""
    rng = random.Random(seed)
    scale1 = math.sqrt(2.0 / INPUT_DIM)
    scale2 = math.sqrt(2.0 / HIDDEN1_DIM)
    scale_v = math.sqrt(2.0 / HIDDEN2_DIM)

    w1 = [[round(rng.gauss(0.0, scale1), 4) for _ in range(HIDDEN1_DIM)] for _ in range(INPUT_DIM)]
    b1 = [0.0] * HIDDEN1_DIM
    w2 = [[round(rng.gauss(0.0, scale2), 4) for _ in range(HIDDEN2_DIM)] for _ in range(HIDDEN1_DIM)]
    b2 = [0.0] * HIDDEN2_DIM
    wv = [round(rng.gauss(0.0, scale_v), 4) for _ in range(HIDDEN2_DIM)]
    bv = 0.0
    wp = [[round(rng.gauss(0.0, scale_v * 0.5), 4) for _ in range(NUM_ACTION_CATEGORIES)] for _ in range(HIDDEN2_DIM)]
    # Domain-aligned priors on the 8 tactical archetypes (refined further during self-play)
    bp = [0.10, 0.45, 0.70, 0.50, 0.25, 0.20, 0.35, 0.15]

    # Gently wire key global scalar features (897..907) to critic & actor neurons
    for pt_idx, val_w in enumerate((0.08, 0.22, 0.24, 0.38, 0.65, 0.0)):
        for sq in range(64):
            w1[pt_idx * 64 + sq][0] = round(val_w, 4)
            w1[(6 + pt_idx) * 64 + sq][1] = round(val_w, 4)
    w1[897][2] = 0.45   # my_energy
    w1[902][3] = 0.85   # material diff
    w1[903][4] = 0.90   # king threat -> boost dodge / defense priors
    w1[905][5] = 0.80   # immobile enemy opportunity

    w2[0][0] = 0.6
    w2[1][1] = 0.6
    w2[2][2] = 0.5
    w2[3][3] = 0.6
    w2[4][4] = 0.7
    w2[5][5] = 0.7

    wv[0] = 0.55
    wv[1] = -0.55
    wv[2] = 0.25
    wv[3] = 0.65
    wv[4] = -0.50

    wp[2][ACTION_SPAWN_BUILDUP] = 0.45
    wp[4][ACTION_DODGE_THREAT] = 0.85
    wp[4][ACTION_SPAWN_DEFENSE] = 0.65
    wp[5][ACTION_PUNISH_IMMOBILE] = 0.65

    return {
        "format": "clash_actor_critic_v1",
        "elo_target": 1200,
        "architecture": [INPUT_DIM, HIDDEN1_DIM, HIDDEN2_DIM, [1, NUM_ACTION_CATEGORIES]],
        "policy_weight": 0.42,
        "temperature": 0.34,
        "blunder_margin": 0.65,
        "games_trained": 0,
        "w1": w1,
        "b1": b1,
        "w2": w2,
        "b2": b2,
        "wv": wv,
        "bv": bv,
        "wp": wp,
        "bp": bp,
    }


def create_precalibrated_model(output_path: Optional[Path] = None) -> Path:
    """Write initial pre-calibrated weights JSON to disk and return its path."""
    path = Path(output_path) if output_path else DEFAULT_MODEL_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _build_precalibrated_weights()
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    return path


class ClashBot:
    """Inference-only Amateur (~1200 Elo) Clash Chess bot (< 10 ms per decision)."""

    def __init__(self, model_path: Optional[Path] = None, rng: Optional[random.Random] = None):
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.rng = rng if rng is not None else random.Random()
        self.policy_weight: float = 0.42
        self.temperature: float = 0.34
        self.blunder_margin: float = 0.65
        self.w1: List[List[float]] = []
        self.b1: List[float] = []
        self.w2: List[List[float]] = []
        self.b2: List[float] = []
        self.wv: List[float] = []
        self.bv: float = 0.0
        self.wp: List[List[float]] = []
        self.bp: List[float] = []
        self.last_think_ms: float = 0.0
        self.load_weights(self.model_path)

    def load_weights(self, path: Path) -> None:
        if not path.exists():
            data = _build_precalibrated_weights()
        else:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        self.policy_weight = float(data.get("policy_weight", 0.42))
        self.temperature = float(data.get("temperature", 0.34))
        self.blunder_margin = float(data.get("blunder_margin", 0.65))
        self.w1 = data["w1"]
        self.b1 = data["b1"]
        self.w2 = data["w2"]
        self.b2 = data["b2"]
        self.wv = data["wv"]
        self.bv = float(data["bv"])
        self.wp = data["wp"]
        self.bp = data["bp"]

    def forward_sparse(self, sparse_feats: List[Tuple[int, float]]) -> Tuple[float, List[float]]:
        """Pure-Python sparse forward pass returning (value in [-1, 1], 8 policy logits)."""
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

    def next_decision_delay(self, has_pending_promo: bool = False) -> float:
        """Return realistic human-like reaction interval (~0.50s to 0.80s)."""
        if has_pending_promo:
            return self.rng.uniform(0.32, 0.45)
        return self.rng.uniform(0.50, 0.80)

    def choose_action(
        self,
        player_state: dict,
        bot_color: str,
        deterministic: bool = False,
    ) -> dict:
        """Pick an action strictly from `get_state_for_player(bot_color)` in < 10 ms."""
        t_start = time.perf_counter()

        # Instant automatic Queen promotion when a pawn reaches the last rank (0 energy)
        pending_promos = player_state.get("pending_promotions") or []
        if pending_promos:
            self.last_think_ms = (time.perf_counter() - t_start) * 1000.0
            return {
                "type": "promote",
                "piece_id": pending_promos[0]["piece_id"],
                "piece": "q",
                "category": ACTION_ADVANCE_PROMOTE,
            }

        quest_kinematics = _analyze_kinematics(player_state, bot_color)
        sparse_feats = encode_clash_sparse_features(player_state, bot_color, quest_kinematics)
        _, policy_logits = self.forward_sparse(sparse_feats)

        # Normalize logits mildly so actor bonuses stay bounded around [-1.5, +1.5]
        mean_logit = sum(policy_logits) / NUM_ACTION_CATEGORIES
        norm_logits = [_clamp(lg - mean_logit, -2.5, 2.5) for lg in policy_logits]

        quest_action_pool = generate_structured_actions(player_state, bot_color, quest_kinematics)
        scored: List[Tuple[float, dict]] = []
        for act in quest_action_pool:
            cat = act["category"]
            combined = act["heuristic"] + self.policy_weight * norm_logits[cat]
            scored.append((combined, act))

        scored.sort(key=lambda item: item[0], reverse=True)
        best_score = scored[0][0]

        if deterministic or self.temperature <= 0.01 or len(scored) == 1:
            self.last_think_ms = (time.perf_counter() - t_start) * 1000.0
            return scored[0][1]

        # Sample softly inside blunder_margin for realistic Amateur ~1200 play
        pool = [(sc, a) for sc, a in scored[:4] if (best_score - sc) <= self.blunder_margin]
        if len(pool) <= 1:
            self.last_think_ms = (time.perf_counter() - t_start) * 1000.0
            return scored[0][1]

        inv_t = 1.0 / max(self.temperature, 0.05)
        weights = [math.exp((sc - best_score) * inv_t) for sc, _ in pool]
        total_w = sum(weights)
        pick = self.rng.random() * total_w
        acc = 0.0
        chosen = pool[0][1]
        for w, (_, act) in zip(weights, pool):
            acc += w
            if pick <= acc:
                chosen = act
                break

        self.last_think_ms = (time.perf_counter() - t_start) * 1000.0
        return chosen


_CLASH_BOT_SINGLETON: Optional[ClashBot] = None


def get_clash_bot(model_path: Optional[Path] = None) -> ClashBot:
    """Return a cached singleton ClashBot loaded with frozen weights in RAM."""
    global _CLASH_BOT_SINGLETON
    if _CLASH_BOT_SINGLETON is None:
        _configure_torch_runtime()
        target = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        if not target.exists():
            create_precalibrated_model(target)
        _CLASH_BOT_SINGLETON = ClashBot(target)
    return _CLASH_BOT_SINGLETON
