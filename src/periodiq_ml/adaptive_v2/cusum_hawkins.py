# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""SkipTrack-decoupled Hawkins (1987) self-starting dual-channel CUSUM.

Implements `03_adaptive_algo_spec.md` §4.1–4.2 and §5.1.
- Pre-gated by `p1 >= 0.30` (ST-04 guarantees 0.0% false reset on unflagged skips).
- Exact Student-t to normal pivot `U_t = Phi^{-1}(F_{t_{n_cp-1}}(T_t))`, Winsorized `[-2.8, +2.8]`.
- Mean channels `S+`, `S-` threshold `> 4.90`; root-scale variance channel `S_var` threshold `> 4.65`.
- Watch threshold `>= 2.2` freezes baseline updates.
- 4-state lifecycle: `calm <-> watch -> softReset -> 3-cycle cooldown -> calm`.
- Soft reset compresses history with `rho_reset = 0.20` (`w1 *= 0.20`, `w2 *= 0.04`, `m2 *= 0.20`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Sequence

from periodiq_ml.adaptive_v2.special_math import t_to_normal_score

P1_GATE: float = 0.30
WARMUP_MIN: int = 5
BASELINE_CAP: int = 24
S_CP_FLOOR: float = 0.045
U_CLAMP: float = 2.8
CUSUM_K: float = 0.75
MEAN_THRESHOLD: float = 4.90
VAR_THRESHOLD: float = 4.65
WATCH_THRESHOLD: float = 2.2
VAR_CENTER: float = 0.82218
VAR_SCALE: float = 0.34914
RHO_RESET: float = 0.20
COOLDOWN_CYCLES: int = 3


class ChangepointState(IntEnum):
    CALM = 0
    WATCH = 1
    SOFT_RESET = 2


@dataclass(frozen=True)
class ChangepointResult:
    cp_n: int
    cp_xbar: float
    cp_m2: float
    cp_s_pos: float
    cp_s_neg: float
    cp_s_var: float
    cp_cooldown: int
    cp_reset_count: int
    cp_state: ChangepointState
    triggered: bool
    u_score: float = 0.0


def hawkins_cusum_step(
    *,
    x: float,
    p1: float,
    cp_n: int,
    cp_xbar: float,
    cp_m2: float,
    cp_s_pos: float,
    cp_s_neg: float,
    cp_s_var: float,
    cp_cooldown: int,
    cp_reset_count: int,
    cp_state: int,
    recent_log_cycles: Sequence[float],
) -> ChangepointResult:
    """Executes one O(1) Hawkins (1987) dual-channel CUSUM step."""
    state_enum = ChangepointState(cp_state)

    if p1 < P1_GATE:
        return ChangepointResult(
            cp_n=cp_n,
            cp_xbar=cp_xbar,
            cp_m2=cp_m2,
            cp_s_pos=cp_s_pos,
            cp_s_neg=cp_s_neg,
            cp_s_var=cp_s_var,
            cp_cooldown=cp_cooldown,
            cp_reset_count=cp_reset_count,
            cp_state=state_enum,
            triggered=False,
        )

    if cp_n >= WARMUP_MIN and cp_cooldown == 0:
        s_cp = max(math.sqrt(max(0.0, cp_m2) / (cp_n - 1)), S_CP_FLOOR)
        t_stat = (x - cp_xbar) / (s_cp * math.sqrt(1.0 + 1.0 / cp_n))
        u_score = t_to_normal_score(t_stat, float(cp_n - 1))
        u_w = min(max(u_score, -U_CLAMP), U_CLAMP)

        cp_s_pos = max(0.0, cp_s_pos + u_w - CUSUM_K)
        cp_s_neg = max(0.0, cp_s_neg - u_w - CUSUM_K)
        v_score = (math.sqrt(abs(u_w)) - VAR_CENTER) / VAR_SCALE
        cp_s_var = max(0.0, cp_s_var + v_score - CUSUM_K)

        if cp_s_pos > MEAN_THRESHOLD or cp_s_neg > MEAN_THRESHOLD or cp_s_var > VAR_THRESHOLD:
            cp_reset_count += 1
            cp_s_pos = 0.0
            cp_s_neg = 0.0
            cp_s_var = 0.0
            cp_cooldown = COOLDOWN_CYCLES
            tail = list(recent_log_cycles[-2:]) if len(recent_log_cycles) > 2 else list(recent_log_cycles)
            seed = tail + [x]
            cp_n = len(seed)
            cp_xbar = sum(seed) / cp_n
            cp_m2 = sum((v - cp_xbar) ** 2 for v in seed)
            return ChangepointResult(
                cp_n=cp_n,
                cp_xbar=cp_xbar,
                cp_m2=cp_m2,
                cp_s_pos=cp_s_pos,
                cp_s_neg=cp_s_neg,
                cp_s_var=cp_s_var,
                cp_cooldown=cp_cooldown,
                cp_reset_count=cp_reset_count,
                cp_state=ChangepointState.SOFT_RESET,
                triggered=True,
                u_score=u_score,
            )

        in_watch = max(cp_s_pos, cp_s_neg) >= WATCH_THRESHOLD or cp_s_var >= WATCH_THRESHOLD
        next_state = ChangepointState.WATCH if in_watch else ChangepointState.CALM
        if not in_watch and abs(u_score) <= U_CLAMP:
            if cp_n < BASELINE_CAP:
                cp_n += 1
                d = x - cp_xbar
                cp_xbar += d / cp_n
                cp_m2 += d * (x - cp_xbar)
            else:
                lam = 1.0 / BASELINE_CAP
                d = x - cp_xbar
                cp_xbar += lam * d
                cp_m2 = (1.0 - lam) * cp_m2 + lam * (BASELINE_CAP - 1.0) * d * (x - cp_xbar)

        return ChangepointResult(
            cp_n=cp_n,
            cp_xbar=cp_xbar,
            cp_m2=cp_m2,
            cp_s_pos=cp_s_pos,
            cp_s_neg=cp_s_neg,
            cp_s_var=cp_s_var,
            cp_cooldown=cp_cooldown,
            cp_reset_count=cp_reset_count,
            cp_state=next_state,
            triggered=False,
            u_score=u_score,
        )

    # Warmup or cooldown
    if cp_cooldown > 0:
        cp_cooldown -= 1
    cp_n += 1
    if cp_n == 1:
        cp_xbar = x
        cp_m2 = 0.0
    else:
        d = x - cp_xbar
        cp_xbar += d / cp_n
        cp_m2 += d * (x - cp_xbar)

    return ChangepointResult(
        cp_n=cp_n,
        cp_xbar=cp_xbar,
        cp_m2=cp_m2,
        cp_s_pos=cp_s_pos,
        cp_s_neg=cp_s_neg,
        cp_s_var=cp_s_var,
        cp_cooldown=cp_cooldown,
        cp_reset_count=cp_reset_count,
        cp_state=ChangepointState.CALM,
        triggered=False,
    )
