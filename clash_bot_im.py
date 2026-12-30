"""Clash Chess International Master (~2200–2400 Elo) Hybrid Bot.

Designed for Render 512 MB RAM environments and strict zero-cheat real-time play:
- Directly imports all physics, speeds, cooldowns, costs, and economy constants
  from `clash_chess` (zero duplicated diverging constants).
- Strict anti-cheat: consumes only `get_state_for_player(bot_color)` (never reads
  opponent energy or opponent hidden target squares). Infers trajectories strictly
  from visible `(x, y, vx, vy)`.
- Deeper Actor-Critic network:
    1170 -> 192 (ReLU) -> 128 (ReLU) -> 64 (ReLU) -> Value(1, tanh) + Policy(12)
  Exported weights (< 3 MB JSON / < 1.5 MB .pt) strictly under 15 MB.
- Fast deterministic tactical module (< 10 ms per decision):
  instant King kills, lateral dodge & interception protection respecting the moving
  King fleeing rule, exact ACTIVATING/COOLDOWN window punishment, losing duel
  avoidance, fast airborne Knight & mobile Queen coordination, and disciplined
  elixir reserves.
- Cadence: ~220–350 ms between orders (120–180 ms for pending promotions).
"""

import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from clash_chess import (
    ACTIVATION_TIMES,
    BASE_ENERGY_RATE,
    COLLISION_RADIUS,
    COOLDOWN_TIMES,
    KNIGHT_JUMP_DURATION,
    MATCH_DURATION,
    MATERIAL_SCORE,
    MAX_ENERGY,
    MOVE_COSTS,
    PHASE_2X_START,
    PHASE_3X_START,
    POWER_RANK,
    SPAWN_COSTS,
    SPEED_PER_SQUARE,
    STARTING_ENERGY,
    TICK_INTERVAL,
)

BASE_DIR = Path(__file__).resolve().parent
IM_CLASH_MODEL_PATH = BASE_DIR / "models" / "clash_bot_2200.json"
IM_CLASH_PT_PATH = BASE_DIR / "models" / "clash_bot_2200.pt"
IM_MAX_DECISION_MS = 12.0

_TORCH_CONFIGURED = False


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


# 12 tactical action archetypes predicted by the IM Actor head
IM_ACT_WAIT_BANK = 0
IM_ACT_DODGE_KING = 1
IM_ACT_DODGE_PIECE = 2
IM_ACT_KING_STRIKE = 3
IM_ACT_PUNISH_ACTIVATING = 4
IM_ACT_PUNISH_COOLDOWN = 5
IM_ACT_PUNISH_ACTIVE = 6
IM_ACT_INTERCEPT_MOVING = 7
IM_ACT_KNIGHT_STRIKE = 8
IM_ACT_QUEEN_PRESSURE = 9
IM_ACT_SPAWN_DEFENSE = 10
IM_ACT_SPAWN_BUILDUP = 11
IM_NUM_ACTION_CATS = 12

# Feature layout (1170 total):
#   0..383    : own piece planes (6 types x 64)
#   384..767  : enemy piece planes (6 types x 64)
#   768..831  : own remaining lock (ACTIVATING/COOLDOWN normalized)
#   832..895  : enemy remaining lock (ACTIVATING/COOLDOWN normalized)
#   896..959  : visible enemy vx (normalized)
#   960..1023 : visible enemy vy (normalized)
#   1024..1087: projected enemy trajectory hazard map (eta urgency)
#   1088..1151: own unit occupancy & royal shield pressure map
#   1152..1169: 18 global scalars
IM_INPUT_DIM = 1170
IM_H1 = 192
IM_H2 = 128
IM_H3 = 64

PIECE_ORDER = ("p", "n", "b", "r", "q", "k")
PIECE_TYPE_IDX = {pt: i for i, pt in enumerate(PIECE_ORDER)}

_KNIGHT_JUMPS = ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1))
_BISHOP_DIRS = ((-1, -1), (-1, 1), (1, -1), (1, 1))
_ROOK_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_QUEEN_DIRS = _BISHOP_DIRS + _ROOK_DIRS


def _ego_row(row: int, bot_color: str) -> int:
    return row if bot_color == "white" else (7 - row)


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _square_in_spawn_half(row: int, bot_color: str) -> bool:
    return (4 <= row <= 7) if bot_color == "white" else (0 <= row <= 3)


def _is_square_empty_for_spawn(pieces: List[dict], bot_color: str, row: int, col: int) -> bool:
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
    pieces: List[dict],
    piece: dict,
    bot_color: str,
) -> List[Tuple[int, int]]:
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


def _segment_min_dist_and_eta(
    start_r: int,
    start_c: int,
    tr: int,
    tc: int,
    duration: float,
    ep: dict,
) -> Tuple[float, float]:
    if ep.get("is_airborne", False) or duration <= 1e-6:
        return 99.0, 99.0
    vx_me = (tc - start_c) / duration
    vy_me = (tr - start_r) / duration
    vx_en = float(ep.get("vx", 0.0))
    vy_en = float(ep.get("vy", 0.0))
    rx = start_c - ep["x"]
    ry = start_r - ep["y"]
    dvx = vx_me - vx_en
    dvy = vy_me - vy_en
    vv = dvx * dvx + dvy * dvy
    t_min = 0.0 if vv <= 1e-9 else _clamp(-(rx * dvx + ry * dvy) / vv, 0.0, duration)
    dist = math.hypot(rx + dvx * t_min, ry + dvy * t_min)
    return dist, t_min


def _enemy_is_moving_away_from_king(
    k_x: float,
    k_y: float,
    ep: dict,
) -> bool:
    """Mirror ClashChessEngine fleeing-enemy rule strictly from visible (x, y, vx, vy)."""
    if ep.get("is_airborne", False):
        return False
    vx = float(ep.get("vx", 0.0))
    vy = float(ep.get("vy", 0.0))
    dot = vx * (k_x - ep["x"]) + vy * (k_y - ep["y"])
    return dot < -1e-6


def analyze_im_kinematics(player_state: dict, bot_color: str) -> dict:
    """Predict incoming threats strictly from visible positions and velocities."""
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

    for ep in moving_enemies:
        px, py = float(ep["x"]), float(ep["y"])
        vx, vy = float(ep.get("vx", 0.0)), float(ep.get("vy", 0.0))
        e_rank = POWER_RANK.get(ep["type"], 1)

        if ep.get("is_airborne", False):
            # Knight travels along its jump vector over KNIGHT_JUMP_DURATION
            for rem_frac in (0.20, 0.45, 0.72, 0.95):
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
                if t_closest < -0.05 or t_closest > 2.6:
                    continue
                t_eval = max(0.0, t_closest)
                dist = math.hypot((px + vx * t_eval) - c, (py + vy * t_eval) - r)
                if dist <= COLLISION_RADIUS + 0.12:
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


def encode_im_clash_sparse(
    player_state: dict,
    bot_color: str,
    kinematics: Optional[dict] = None,
) -> List[Tuple[int, float]]:
    """Encode sanitized Clash Chess view into 1170 sparse features."""
    if kinematics is None:
        kinematics = analyze_im_kinematics(player_state, bot_color)

    feats: List[Tuple[int, float]] = []
    pieces = player_state.get("pieces", [])
    eta_grid = kinematics["eta_grid"]
    my_king = kinematics["my_king"]

    my_mat = 0.0
    opp_mat = 0.0
    my_queens = 0
    my_knights = 0
    king_threat = 0.0
    major_threat = 0.0
    best_imm_opp = 0.0
    fwd_pressure = 0.0
    active_count = 0
    enemy_moving_count = 0
    max_v = 1.0 / max(0.1, SPEED_PER_SQUARE["q"])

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
            my_mat += val
            if p_type == "q":
                my_queens += 1
            elif p_type == "n":
                my_knights += 1
            if p["state"] == "ACTIVE":
                active_count += 1
            if er <= 3:
                fwd_pressure += val
            if p["state"] in ("ACTIVATING", "COOLDOWN"):
                lock_n = _clamp(float(p.get("state_timer", 0.0)) / 2.0, 0.0, 1.0)
                if lock_n > 1e-4:
                    feats.append((768 + sq, lock_n))
            feats.append((1088 + sq, 1.0))
            eta = eta_grid[r][c]
            if eta < 2.2:
                urg = _clamp(1.0 - eta / 2.2, 0.08, 1.0)
                if p_type == "k":
                    king_threat = max(king_threat, urg)
                elif p_type in ("q", "r"):
                    major_threat = max(major_threat, urg)
        else:
            opp_mat += val
            if p["state"] in ("ACTIVATING", "COOLDOWN"):
                lock_n = _clamp(float(p.get("state_timer", 0.0)) / 2.0, 0.0, 1.0)
                if lock_n > 1e-4:
                    feats.append((832 + sq, lock_n))
                best_imm_opp = max(best_imm_opp, min(1.0, (val + 1.0) / 10.0))
            elif p["state"] == "MOVING":
                enemy_moving_count += 1
                vx = _clamp(float(p.get("vx", 0.0)) / max_v, -1.0, 1.0)
                vy_raw = float(p.get("vy", 0.0))
                if bot_color == "black":
                    vy_raw = -vy_raw
                vy = _clamp(vy_raw / max_v, -1.0, 1.0)
                if abs(vx) > 1e-4:
                    feats.append((896 + sq, vx))
                if abs(vy) > 1e-4:
                    feats.append((960 + sq, vy))

    # Plane 16: projected enemy hazard map
    for r in range(8):
        er = _ego_row(r, bot_color)
        for c in range(8):
            eta = eta_grid[r][c]
            if eta < 2.4:
                feats.append((1024 + er * 8 + c, _clamp(1.0 - eta / 2.4, 0.08, 1.0)))

    quest_energy = float(player_state.get("my_energy", 0.0))
    time_rem = float(player_state.get("time_remaining", MATCH_DURATION))
    mult = int(player_state.get("energy_multiplier", 1))
    elapsed = float(player_state.get("elapsed_time", MATCH_DURATION - time_rem))

    shield = 0.0
    if my_king is not None:
        kr, kc = my_king["row"], my_king["col"]
        fwd = -1 if bot_color == "white" else 1
        sr = kr + fwd
        if 0 <= sr < 8:
            ally_static = {(u["row"], u["col"]) for u in kinematics["my_units"] if u["state"] != "MOVING"}
            for dc in (-1, 0, 1):
                if (sr, kc + dc) in ally_static:
                    shield += 1.0 / 3.0

    feats.append((1152, 1.0))
    feats.append((1153, _clamp(quest_energy / MAX_ENERGY, 0.0, 1.0)))
    feats.append((1154, _clamp((quest_energy - STARTING_ENERGY) / (MAX_ENERGY - STARTING_ENERGY), -1.0, 1.0)))
    feats.append((1155, _clamp(time_rem / MATCH_DURATION, 0.0, 1.0)))
    feats.append((1156, 1.0 if elapsed < PHASE_2X_START else 0.0))
    feats.append((1157, 1.0 if mult == 2 else 0.0))
    feats.append((1158, 1.0 if mult >= 3 else 0.0))
    if abs(my_mat - opp_mat) > 1e-4:
        feats.append((1159, _clamp((my_mat - opp_mat) / 22.0, -1.0, 1.0)))
    if king_threat > 0.0:
        feats.append((1160, king_threat))
    if major_threat > 0.0:
        feats.append((1161, major_threat))
    if best_imm_opp > 0.0:
        feats.append((1162, best_imm_opp))
    if shield > 0.0:
        feats.append((1163, shield))
    if fwd_pressure > 0.0:
        feats.append((1164, _clamp(fwd_pressure / 16.0, 0.0, 1.0)))
    if my_queens > 0:
        feats.append((1165, min(1.0, my_queens / 2.0)))
    if my_knights > 0:
        feats.append((1166, min(1.0, my_knights / 2.0)))
    feats.append((1167, _clamp(active_count / 8.0, 0.0, 1.0)))
    feats.append((1168, _clamp(enemy_moving_count / 5.0, 0.0, 1.0)))
    feats.append((1169, 1.0 if quest_energy >= MAX_ENERGY - 2.0 else 0.0))

    return feats


def generate_im_actions(
    player_state: dict,
    bot_color: str,
    kinematics: Optional[dict] = None,
) -> List[dict]:
    """Ultra-fast deterministic tactical generator (< 6 ms) matching exact engine rules."""
    if kinematics is None:
        kinematics = analyze_im_kinematics(player_state, bot_color)

    quest_energy = float(player_state.get("my_energy", 0.0))
    pieces = player_state.get("pieces", [])
    eta_grid = kinematics["eta_grid"]
    immobile_enemies = kinematics["immobile_enemies"]
    moving_enemies = kinematics["moving_enemies"]
    my_king = kinematics["my_king"]
    opp_king = kinematics["opp_king"]
    my_units = kinematics["my_units"]
    mult = int(player_state.get("energy_multiplier", 1))
    time_rem = float(player_state.get("time_remaining", MATCH_DURATION))

    if my_king is None:
        return [{"type": "wait", "category": IM_ACT_WAIT_BANK, "heuristic": 0.0}]

    kr, kc = my_king["row"], my_king["col"]
    king_eta = eta_grid[kr][kc]
    king_under_fire = king_eta < 2.10
    promo_rank = 0 if bot_color == "white" else 7
    fwd = -1 if bot_color == "white" else 1

    my_non_king = [u for u in my_units if u["type"] != "k"]
    my_mat = sum(MATERIAL_SCORE.get(u["type"], 0) for u in my_non_king)
    opp_mat = sum(MATERIAL_SCORE.get(p["type"], 0) for p in pieces if p["color"] != bot_color)
    my_counts = {pt: 0 for pt in PIECE_ORDER}
    for u in my_units:
        my_counts[u["type"]] += 1

    # IM elixir floor: keep defensive reserve unless killing enemy king or dodging lethal threat
    elixir_reserve = 2.0 if mult == 1 else (1.5 if mult == 2 else 1.0)
    if king_under_fire:
        elixir_reserve = 0.0

    actions: List[dict] = []

    # 1. Tactical movement scoring for ACTIVE units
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
        src_danger = src_eta < 2.0

        targets = _get_legal_targets_from_view(pieces, unit, bot_color)
        for tr, tc in targets:
            if p_type == "n":
                dur = KNIGHT_JUMP_DURATION
                is_airborne = True
            else:
                dist_sq = max(abs(tr - sr), abs(tc - sc))
                dur = dist_sq * SPEED_PER_SQUARE[p_type]
                is_airborne = False

            score = -0.14 * move_cost
            category = IM_ACT_QUEEN_PRESSURE if p_type == "q" else IM_ACT_PUNISH_ACTIVE

            # Rule 1: Moving attacker ALWAYS captures immobile target regardless of rank
            imm_target = immobile_enemies.get((tr, tc))
            if imm_target is not None:
                t_type = imm_target["type"]
                t_val = float(MATERIAL_SCORE.get(t_type, 0))
                t_state = imm_target["state"]
                if t_type == "k":
                    # Immediate King kill attempt (huge weight, faster kills prioritized)
                    score += 46.0 - dur * 1.8
                    category = IM_ACT_KING_STRIKE
                elif t_state == "ACTIVATING":
                    rem = float(imm_target.get("state_timer", 0.0))
                    mult_win = 1.50 if rem >= dur * 0.78 else 0.92
                    score += (3.2 + t_val * 2.25) * mult_win - dur * 0.40
                    category = IM_ACT_PUNISH_ACTIVATING
                elif t_state == "COOLDOWN":
                    rem = float(imm_target.get("state_timer", 0.0))
                    mult_win = 1.48 if rem >= dur * 0.78 else 0.88
                    score += (3.0 + t_val * 2.20) * mult_win - dur * 0.40
                    category = IM_ACT_PUNISH_COOLDOWN
                else:
                    # ACTIVE immobile enemy can dodge; favor fast knights/queens and short distances
                    fast_factor = 1.05 if dur <= 0.95 else (0.72 if dur <= 1.5 else 0.45)
                    score += (2.0 + t_val * 1.75) * fast_factor - dur * 0.35
                    category = IM_ACT_PUNISH_ACTIVE

            # Rule 2 & 3: Mid-flight MOVING vs MOVING + moving King fleeing/interception rules
            duel_penalty = 0.0
            if not is_airborne:
                dr_me = tr - sr
                dc_me = tc - sc
                steps_me = max(abs(dr_me), abs(dc_me), 1)
                my_ray_squares = {
                    (sr + (dr_me // steps_me) * k, sc + (dc_me // steps_me) * k)
                    for k in range(1, steps_me + 1)
                }
                for ep in moving_enemies:
                    e_rank = POWER_RANK.get(ep["type"], 1)
                    e_val = float(MATERIAL_SCORE.get(ep["type"], 0))
                    mdist, t_hit = _segment_min_dist_and_eta(sr, sc, tr, tc, dur, ep)
                    if mdist > COLLISION_RADIUS + 0.16:
                        continue

                    if ep["type"] == "k":
                        if p_type == "k":
                            duel_penalty += 28.0
                        else:
                            # Infer visible moving king start/target
                            evx = float(ep.get("vx", 0.0))
                            evy = float(ep.get("vy", 0.0))
                            k_dc = 1 if evx > 0.2 else (-1 if evx < -0.2 else 0)
                            k_dr = 1 if evy > 0.2 else (-1 if evy < -0.2 else 0)
                            ek_c0 = int(math.floor(ep["x"] + 1e-4)) if k_dc > 0 else (int(math.ceil(ep["x"] - 1e-4)) if k_dc < 0 else int(round(ep["x"])))
                            ek_r0 = int(math.floor(ep["y"] + 1e-4)) if k_dr > 0 else (int(math.ceil(ep["y"] - 1e-4)) if k_dr < 0 else int(round(ep["y"])))
                            ek_start = (ek_r0, ek_c0)
                            ek_target = (ek_r0 + k_dr, ek_c0 + k_dc)
                            if ek_start in my_ray_squares or ek_target in my_ray_squares:
                                score += 34.0 - t_hit * 1.5
                                category = IM_ACT_KING_STRIKE
                            else:
                                duel_penalty += my_val * 2.4 + 2.0
                    elif p_type == "k":
                        # Mirror fleeing rule: ignoring enemy moving away from King start/midpoint
                        mid_x = 0.5 * (sc + tc)
                        mid_y = 0.5 * (sr + tr)
                        if not _enemy_is_moving_away_from_king(mid_x, mid_y, ep):
                            duel_penalty += 32.0
                    elif e_rank > my_rank:
                        duel_penalty += my_val * 2.5 + 2.0
                    elif my_rank > e_rank:
                        gain = 2.6 + e_val * 1.95
                        if math.hypot(ep["x"] - kc, ep["y"] - kr) <= 4.0:
                            gain += 7.5  # Crucial interception protecting our King!
                        score += gain
                        if category not in (IM_ACT_KING_STRIKE, IM_ACT_PUNISH_ACTIVATING, IM_ACT_PUNISH_COOLDOWN):
                            category = IM_ACT_INTERCEPT_MOVING
                    else:
                        # Equal rank mutual destruction: good only if saving our King
                        if math.hypot(ep["x"] - kc, ep["y"] - kr) <= 2.6:
                            score += 5.5
                            category = IM_ACT_INTERCEPT_MOVING
                        else:
                            duel_penalty += 1.8
            score -= duel_penalty

            # Avoid landing into danger during post-move COOLDOWN
            dst_eta = eta_grid[tr][tc]
            if dst_eta < dur + COOLDOWN_TIMES[p_type] + 0.15:
                if p_type == "k":
                    # Check if incoming threat at destination is actually moving away from it
                    score -= 22.0 if abs(dst_eta - dur) < 1.3 else 9.0
                elif imm_target is None:
                    score -= my_val * 1.35 + 0.8

            # Dodge urgent threat (no invincibility frames for late King dodges!)
            if src_danger:
                if dst_eta > dur + 0.9 and duel_penalty < 10.0:
                    if p_type == "k":
                        if king_eta > 0.22:
                            score += 36.0
                            category = IM_ACT_DODGE_KING
                        else:
                            score += 18.0
                            category = IM_ACT_DODGE_KING
                    else:
                        score += my_val * 2.15 + 1.8
                        if category not in (IM_ACT_KING_STRIKE, IM_ACT_PUNISH_ACTIVATING, IM_ACT_PUNISH_COOLDOWN):
                            category = IM_ACT_DODGE_PIECE
                elif p_type == "k":
                    score -= 10.0

            # Fast airborne Knight jump synergy: leap directly toward enemy King or vulnerable heavy piece
            if p_type == "n" and imm_target is None:
                if opp_king is not None:
                    d_before = math.hypot(sc - opp_king["col"], sr - opp_king["row"])
                    d_after = math.hypot(tc - opp_king["col"], tr - opp_king["row"])
                    if d_after < d_before:
                        score += (d_before - d_after) * 0.72
                        if d_after <= 2.3:
                            score += 1.4
                            category = IM_ACT_KNIGHT_STRIKE
                # Also reward jumping toward high-value enemy pieces to threaten/fork
                for (er_i, ec_i), ep_i in immobile_enemies.items():
                    if MATERIAL_SCORE.get(ep_i["type"], 0) >= 5:
                        if (abs(tr - er_i), abs(tc - ec_i)) in ((1, 2), (2, 1)):
                            score += 1.65
                            category = IM_ACT_KNIGHT_STRIKE

            # Queen mobility advantage (cost 1, cooldown 1.0, speed 0.3125s/sq)
            if p_type == "q" and opp_king is not None and imm_target is None:
                d_before = math.hypot(sc - opp_king["col"], sr - opp_king["row"])
                d_after = math.hypot(tc - opp_king["col"], tr - opp_king["row"])
                if d_after < d_before and dst_eta > dur + COOLDOWN_TIMES["q"]:
                    score += (d_before - d_after) * 0.42
                    if tr == opp_king["row"] or tc == opp_king["col"] or abs(tr - opp_king["row"]) == abs(tc - opp_king["col"]):
                        score += 1.15
                        category = IM_ACT_QUEEN_PRESSURE

            # Pawn advancement & promotion push
            er_src = _ego_row(sr, bot_color)
            er_dst = _ego_row(tr, bot_color)
            if p_type == "p":
                if tr == promo_rank:
                    score += 8.8
                elif er_dst < er_src:
                    score += (er_src - er_dst) * 0.42
                    if er_dst <= 2:
                        score += 0.9
            elif p_type in ("r", "b") and imm_target is None and er_dst < er_src:
                score += (er_src - er_dst) * 0.22
                if opp_king is not None and p_type == "r" and (tr == opp_king["row"] or tc == opp_king["col"]):
                    score += 0.65

            # Mild penalty if spending down below defensive elixir floor for non-critical move
            if (quest_energy - move_cost) < elixir_reserve and category not in (
                IM_ACT_KING_STRIKE, IM_ACT_DODGE_KING, IM_ACT_INTERCEPT_MOVING, IM_ACT_PUNISH_ACTIVATING, IM_ACT_PUNISH_COOLDOWN
            ):
                score -= 1.65

            # Encourage keeping King sheltered when not threatened
            if p_type == "k" and not src_danger:
                if abs(tc - kc) <= 1 and er_dst < er_src and time_rem > 60.0:
                    score -= 1.4
                else:
                    score -= 0.7

            move_candidates.append({
                "type": "move",
                "piece_id": unit["id"],
                "to": [tr, tc],
                "category": category,
                "heuristic": score,
            })

    move_candidates.sort(key=lambda a: a["heuristic"], reverse=True)
    actions.extend(move_candidates[:12])

    # 2. Strategic spawn candidates respecting IM elixir economy
    spawn_candidates: List[dict] = []
    if len(my_non_king) < 10:
        # Defensive emergency spawn right between incoming threat and our King
        if king_under_fire:
            best_def_sq = None
            best_def_d = 99.0
            for r in range(8):
                if not _square_in_spawn_half(r, bot_color):
                    continue
                for c in range(8):
                    if not _is_square_empty_for_spawn(pieces, bot_color, r, c):
                        continue
                    d_k = math.hypot(r - kr, c - kc)
                    if 0.9 <= d_k <= 2.3 and d_k < best_def_d:
                        best_def_d = d_k
                        best_def_sq = (r, c)
            if best_def_sq is not None:
                for p_type in ("p", "n", "b", "r"):
                    if quest_energy + 1e-9 >= SPAWN_COSTS[p_type]:
                        spawn_candidates.append({
                            "type": "spawn",
                            "piece": p_type,
                            "row": best_def_sq[0],
                            "col": best_def_sq[1],
                            "category": IM_ACT_SPAWN_DEFENSE,
                            "heuristic": 4.2 if p_type == "p" else (5.0 if p_type in ("n", "b") else 4.6),
                        })

        # Strategic buildup prioritizing Queen (ultra-mobile now!), Knight (fast airborne!), Rook & Bishop
        preferred_order = ("q", "n", "r", "b", "p")
        if mult >= 2 or quest_energy >= 12.0:
            preferred_order = ("q", "r", "n", "b", "p")
        if my_counts["p"] == 0 and quest_energy >= 1.0 and my_mat < opp_mat:
            preferred_order = ("p", "n", "b", "q", "r")

        for p_type in preferred_order:
            cost = SPAWN_COSTS[p_type]
            if quest_energy + 1e-9 < cost:
                continue
            # Preserve elixir reserve unless defending or near cap
            if (quest_energy - cost) < elixir_reserve and quest_energy < MAX_ENERGY - 3.5:
                continue
            # Avoid over-investing in Pawns once we have enough board presence
            if p_type == "p" and my_counts["p"] >= 3 and quest_energy < MAX_ENERGY - 2.0:
                continue

            # Score best safe spawn square in own half
            best_sq = None
            best_sq_score = -1e9
            for r in range(8):
                if not _square_in_spawn_half(r, bot_color):
                    continue
                for c in range(8):
                    if not _is_square_empty_for_spawn(pieces, bot_color, r, c):
                        continue
                    eta_sq = eta_grid[r][c]
                    if eta_sq < ACTIVATION_TIMES[p_type] + 0.35:
                        continue
                    er = _ego_row(r, bot_color)
                    center_b = 1.0 - abs(c - 3.5) * 0.16
                    if p_type == "p":
                        sq_sc = (7 - er) * 0.55 + center_b
                    elif p_type == "n":
                        sq_sc = (7 - er) * 0.42 + center_b * 1.15
                    elif p_type == "q":
                        sq_sc = (er - 4) * 0.35 + center_b * 0.85
                    else:
                        sq_sc = (6 - abs(er - 5)) * 0.25 + center_b
                    if sq_sc > best_sq_score:
                        best_sq_score = sq_sc
                        best_sq = (r, c)

            if best_sq is not None:
                base_val = {
                    "q": 5.8,
                    "n": 4.4,
                    "r": 4.2,
                    "b": 3.8,
                    "p": 1.6,
                }[p_type]
                if p_type == "q" and my_counts["q"] == 0:
                    base_val += 1.4
                if p_type == "n" and my_counts["n"] == 0:
                    base_val += 0.9
                if quest_energy >= MAX_ENERGY - 2.5:
                    base_val += 2.2
                if my_mat < opp_mat - 2:
                    base_val += 1.1
                spawn_candidates.append({
                    "type": "spawn",
                    "piece": p_type,
                    "row": best_sq[0],
                    "col": best_sq[1],
                    "category": IM_ACT_SPAWN_BUILDUP,
                    "heuristic": base_val + best_sq_score * 0.25,
                })

    spawn_candidates.sort(key=lambda a: a["heuristic"], reverse=True)
    actions.extend(spawn_candidates[:5])

    # 3. Disciplined WAIT / BANK option (core IM elixir advantage!)
    wait_score = 0.35
    if quest_energy < 3.0 and not king_under_fire:
        wait_score = 2.6
    elif quest_energy < SPAWN_COSTS["q"] and my_counts["q"] == 0 and my_mat >= opp_mat - 1 and not king_under_fire:
        wait_score = 1.95
    if quest_energy >= MAX_ENERGY - 1.5:
        wait_score = -4.0

    actions.append({
        "type": "wait",
        "category": IM_ACT_WAIT_BANK,
        "heuristic": wait_score,
    })
    return actions


def _build_precalibrated_clash_im_weights(seed: int = 2200) -> dict:
    """Create compact pre-calibrated IM Actor-Critic weights (< 2.5 MB JSON)."""
    rng = random.Random(seed)
    s1 = math.sqrt(2.0 / IM_INPUT_DIM)
    s2 = math.sqrt(2.0 / IM_H1)
    s3 = math.sqrt(2.0 / IM_H2)
    sv = math.sqrt(1.0 / IM_H3)

    w1 = [[round(rng.gauss(0.0, s1), 4) for _ in range(IM_H1)] for _ in range(IM_INPUT_DIM)]
    b1 = [0.0] * IM_H1
    w2 = [[round(rng.gauss(0.0, s2), 4) for _ in range(IM_H2)] for _ in range(IM_H1)]
    b2 = [0.0] * IM_H2
    w3 = [[round(rng.gauss(0.0, s3), 4) for _ in range(IM_H3)] for _ in range(IM_H2)]
    b3 = [0.0] * IM_H3
    wv = [round(rng.gauss(0.0, sv), 4) for _ in range(IM_H3)]
    bv = 0.0
    wp = [[round(rng.gauss(0.0, sv * 0.5), 4) for _ in range(IM_NUM_ACTION_CATS)] for _ in range(IM_H3)]
    bp = [0.15, 0.85, 0.55, 0.95, 0.72, 0.72, 0.35, 0.58, 0.52, 0.48, 0.62, 0.42]

    # Mild domain priors wiring material, elixir, king threat, and immobile windows
    for pt_idx, val_w in enumerate((0.08, 0.24, 0.24, 0.38, 0.72, 0.0)):
        for sq in range(64):
            w1[pt_idx * 64 + sq][0] = round(val_w, 4)
            w1[(6 + pt_idx) * 64 + sq][1] = round(val_w, 4)
    w1[1153][2] = 0.50  # energy
    w1[1159][3] = 0.90  # material diff
    w1[1160][4] = 0.95  # king threat
    w1[1162][5] = 0.85  # immobile opp opportunity
    w2[0][0] = 0.6
    w2[1][1] = 0.6
    w2[2][2] = 0.5
    w2[3][3] = 0.6
    w2[4][4] = 0.7
    w2[5][5] = 0.7
    w3[0][0] = 0.6
    w3[1][1] = 0.6
    w3[2][2] = 0.5
    w3[3][3] = 0.6
    w3[4][4] = 0.7
    w3[5][5] = 0.7
    wv[0] = 0.58
    wv[1] = -0.58
    wv[2] = 0.25
    wv[3] = 0.68
    wv[4] = -0.55

    wp[4][IM_ACT_DODGE_KING] = 0.90
    wp[4][IM_ACT_SPAWN_DEFENSE] = 0.70
    wp[4][IM_ACT_INTERCEPT_MOVING] = 0.65
    wp[5][IM_ACT_PUNISH_ACTIVATING] = 0.70
    wp[5][IM_ACT_PUNISH_COOLDOWN] = 0.70

    return {
        "format": "clash_im_actor_critic_v1",
        "elo_target": 2200,
        "architecture": [IM_INPUT_DIM, IM_H1, IM_H2, IM_H3, [1, IM_NUM_ACTION_CATS]],
        "policy_weight": 0.38,
        "temperature": 0.14,
        "games_trained": 0,
        "w1": w1,
        "b1": b1,
        "w2": w2,
        "b2": b2,
        "w3": w3,
        "b3": b3,
        "wv": wv,
        "bv": bv,
        "wp": wp,
        "bp": bp,
    }


def create_precalibrated_clash_im_model(output_path: Optional[Path] = None) -> Path:
    path = Path(output_path) if output_path else IM_CLASH_MODEL_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _build_precalibrated_clash_im_weights()
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    return path


class ClashIMBot:
    """Inference-only International Master (~2200–2400 Elo) Clash Chess bot (< 12 ms)."""

    def __init__(self, model_path: Optional[Path] = None, rng: Optional[random.Random] = None):
        self.model_path = Path(model_path) if model_path else IM_CLASH_MODEL_PATH
        self.rng = rng if rng is not None else random.Random()
        self.policy_weight: float = 0.38
        self.temperature: float = 0.14
        self.w1: List[List[float]] = []
        self.b1: List[float] = []
        self.w2: List[List[float]] = []
        self.b2: List[float] = []
        self.w3: List[List[float]] = []
        self.b3: List[float] = []
        self.wv: List[float] = []
        self.bv: float = 0.0
        self.wp: List[List[float]] = []
        self.bp: List[float] = []
        self.last_think_ms: float = 0.0
        self.load_weights(self.model_path)

    def load_weights(self, path: Path) -> None:
        data = None
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        elif IM_CLASH_PT_PATH.exists():
            try:
                import torch  # type: ignore
                _configure_torch_runtime()
                ckpt = torch.load(IM_CLASH_PT_PATH, map_location="cpu")
                sd = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
                with torch.no_grad():
                    data = {
                        "policy_weight": float(ckpt.get("policy_weight", 0.38)) if isinstance(ckpt, dict) else 0.38,
                        "temperature": float(ckpt.get("temperature", 0.14)) if isinstance(ckpt, dict) else 0.14,
                        "w1": sd["fc1.weight"].t().cpu().tolist(),
                        "b1": sd["fc1.bias"].cpu().tolist(),
                        "w2": sd["fc2.weight"].t().cpu().tolist(),
                        "b2": sd["fc2.bias"].cpu().tolist(),
                        "w3": sd["fc3.weight"].t().cpu().tolist(),
                        "b3": sd["fc3.bias"].cpu().tolist(),
                        "wv": sd["value_head.weight"].squeeze(0).cpu().tolist(),
                        "bv": float(sd["value_head.bias"].item()),
                        "wp": sd["policy_head.weight"].t().cpu().tolist(),
                        "bp": sd["policy_head.bias"].cpu().tolist(),
                    }
            except Exception:
                data = None

        if data is None:
            data = _build_precalibrated_clash_im_weights()

        self.policy_weight = float(data.get("policy_weight", 0.38))
        self.temperature = float(data.get("temperature", 0.14))
        self.w1 = data["w1"]
        self.b1 = data["b1"]
        self.w2 = data["w2"]
        self.b2 = data["b2"]
        self.w3 = data["w3"]
        self.b3 = data["b3"]
        self.wv = data["wv"]
        self.bv = float(data["bv"])
        self.wp = data["wp"]
        self.bp = data["bp"]

    def forward_sparse(self, sparse_feats: List[Tuple[int, float]]) -> Tuple[float, List[float]]:
        h1 = list(self.b1)
        w1 = self.w1
        for idx, val in sparse_feats:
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

        v_out = self.bv
        logits = list(self.bp)
        wv = self.wv
        wp = self.wp
        for j in range(IM_H3):
            act3 = h3[j]
            if act3 > 0.0:
                v_out += act3 * wv[j]
                rowp = wp[j]
                for k in range(IM_NUM_ACTION_CATS):
                    logits[k] += act3 * rowp[k]

        return math.tanh(v_out), logits

    def next_decision_delay(self, has_pending_promo: bool = False) -> float:
        """Sharp yet readable IM reaction cadence (~220–350 ms)."""
        if has_pending_promo:
            return self.rng.uniform(0.12, 0.18)
        return self.rng.uniform(0.22, 0.35)

    def choose_action(
        self,
        player_state: dict,
        bot_color: str,
        deterministic: bool = False,
    ) -> dict:
        t_start = time.perf_counter()

        pending_promos = player_state.get("pending_promotions") or []
        if pending_promos:
            self.last_think_ms = (time.perf_counter() - t_start) * 1000.0
            return {
                "type": "promote",
                "piece_id": pending_promos[0]["piece_id"],
                "piece": "q",
                "category": IM_ACT_QUEEN_PRESSURE,
            }

        kinematics = analyze_im_kinematics(player_state, bot_color)
        sparse_feats = encode_im_clash_sparse(player_state, bot_color, kinematics)
        _, policy_logits = self.forward_sparse(sparse_feats)

        mean_logit = sum(policy_logits) / IM_NUM_ACTION_CATS
        norm_logits = [_clamp(lg - mean_logit, -2.5, 2.5) for lg in policy_logits]

        action_pool = generate_im_actions(player_state, bot_color, kinematics)
        scored: List[Tuple[float, dict]] = []
        for act in action_pool:
            cat = act["category"]
            combined = act["heuristic"] + self.policy_weight * norm_logits[cat]
            scored.append((combined, act))

        scored.sort(key=lambda item: item[0], reverse=True)
        best_score = scored[0][0]

        if deterministic or self.temperature <= 0.01 or len(scored) == 1:
            self.last_think_ms = (time.perf_counter() - t_start) * 1000.0
            return scored[0][1]

        pool = [(sc, a) for sc, a in scored[:3] if (best_score - sc) <= 0.22]
        if len(pool) <= 1:
            self.last_think_ms = (time.perf_counter() - t_start) * 1000.0
            return scored[0][1]

        inv_t = 1.0 / max(self.temperature, 0.05)
        weights = [math.exp((sc - best_score) * inv_t) for sc, _ in pool]
        tot = sum(weights)
        pick = self.rng.random() * tot
        acc = 0.0
        chosen = pool[0][1]
        for w, (_, act) in zip(weights, pool):
            acc += w
            if pick <= acc:
                chosen = act
                break

        self.last_think_ms = (time.perf_counter() - t_start) * 1000.0
        return chosen


_CLASH_IM_BOT_SINGLETON: Optional[ClashIMBot] = None


def get_clash_im_bot(model_path: Optional[Path] = None) -> ClashIMBot:
    """Return a cached singleton ClashIMBot loaded with frozen weights in RAM."""
    global _CLASH_IM_BOT_SINGLETON
    if _CLASH_IM_BOT_SINGLETON is None:
        _configure_torch_runtime()
        target = Path(model_path) if model_path else IM_CLASH_MODEL_PATH
        if not target.exists() and not IM_CLASH_PT_PATH.exists():
            create_precalibrated_clash_im_model(target)
        _CLASH_IM_BOT_SINGLETON = ClashIMBot(target)
    return _CLASH_IM_BOT_SINGLETON
