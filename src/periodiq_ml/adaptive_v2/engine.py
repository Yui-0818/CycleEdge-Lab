# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Adaptive Statistical Core v2 Engine (`statistical_adaptive_v2`).

Implements:
- `AdaptiveModelState` (`schema_version = 2`, Conflict Resolution #2 — never collides with v1
  `StatisticalModelState`): 28 scalars + ring buffer <= 12, JSON < 1 KB.
- O(1) incremental `ingest_cycle` and deterministic full `replay_cycles`.
- Day-by-day conditional inference with configurable 80% quantiles (`[q10, q50, q90]` and
  asymmetric `[q12, q50, q92]`) per Conflict Resolution #4, plus `[q15, q50, q85]` for spec check.
- `C^1` Hermite smoothstep gating `g(n_eff)` per Conflict Resolution #5.
- Conservative ovulation window estimation & `extra_signals` luteal-phase NIG learning hook.
- Exact 7-dim causal feature extractor matching Blueprint §2.2 & Conflict Resolution #1
  (`stat.cld_med = median(|y_k - y_{k-1}|)`).
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Optional, Sequence

from periodiq_ml.adaptive_v2.cusum_hawkins import (
    RHO_RESET,
    ChangepointState,
    hawkins_cusum_step,
)
from periodiq_ml.adaptive_v2.log_nig_welford import (
    C_VAR_FISHER,
    GAMMA,
    MAX_CYCLE_DAYS,
    MIN_CYCLE_DAYS,
    S_PRED_FLOOR,
    LogNigPosterior,
    compute_posterior,
    huber_weights,
    lookup_age_prior,
    student_t_quantiles,
    welford_step,
)
from periodiq_ml.adaptive_v2.skiptrack_fw import (
    SKIP_ALPHA_INIT,
    SKIP_BETA_INIT,
    completed_cycle_p1,
    day_by_day_update,
    skip_prior_probs,
    update_skip_beta,
)
from periodiq_ml.adaptive_v2.special_math import (
    hermite_smoothstep,
    norm_cdf,
    round_half_even,
)

LUTEAL_MU_INIT: float = 12.4
LUTEAL_KAPPA_INIT: float = 0.50
LUTEAL_ALPHA_INIT: float = 2.5
LUTEAL_BETA_INIT: float = 8.64  # 1.5 * 2.4^2
LUTEAL_DECAY: float = 0.90
LUTEAL_MIN_DAYS: float = 6.0
LUTEAL_MAX_DAYS: float = 20.0
RECENT_BUFFER_MAX: int = 12

FEATURE_KEYS_V1: tuple[str, ...] = (
    "stat.lag1_dev",
    "stat.sd_raw_eb",
    "stat.cld_med",
    "stat.n_eff",
    "stat.anom_rate",
    "profile.age_years",
    "profile.age_is_missing",
)


class OvulationConfidenceTier(str, Enum):
    ANCHORED = "anchored"
    MODERATE_CALENDAR = "moderateCalendar"
    LOW_CONFIDENCE_WIDE = "lowConfidenceWide"
    SUPPRESSED_IRREGULAR = "suppressedIrregular"


@dataclass(frozen=True)
class OvulationAnchor:
    """External biological ovulation anchor from `PredictionContext.extraSignals`."""

    ovulation_day_offset: float
    error_sd: float
    source_tag: str
    anchor_weight: float = 1.0


@dataclass(frozen=True)
class OvulationWindowResult:
    tier: OvulationConfidenceTier
    ovulation_day_offset: Optional[float]
    window_start_offset: Optional[float]
    window_end_offset: Optional[float]
    sigma_o: float
    confidence: float
    wide_80_lo: float
    wide_80_hi: float


@dataclass(frozen=True)
class AdaptiveModelState:
    """Minimal persisted state for `statistical_adaptive_v2` (Conflict #2).

    28 scalar fields + ring buffer capped at 12 log cycle lengths; JSON < 1 KB.
    """

    # Metadata & sync (3)
    schema_version: int = 2
    age_bucket_used: Optional[int] = None
    last_processed_start_iso: Optional[str] = None
    # Log-NIG prior anchors (4)
    mu0: float = 3.367295829986474
    kappa0: float = 0.5036420395421436
    alpha0: float = 2.5
    beta0: float = 0.01815
    # Discounted robust Welford sufficient stats (5)
    w1: float = 0.0
    w2: float = 0.0
    x_bar: float = 3.367295829986474
    m2: float = 0.0
    valid_count: int = 0
    # SkipTrack Beta adherence posterior (2)
    skip_alpha: float = SKIP_ALPHA_INIT
    skip_beta: float = SKIP_BETA_INIT
    # Hawkins self-starting CUSUM state (9)
    cp_n: int = 0
    cp_xbar: float = 3.367295829986474
    cp_m2: float = 0.0
    cp_s_pos: float = 0.0
    cp_s_neg: float = 0.0
    cp_s_var: float = 0.0
    cp_cooldown: int = 0
    cp_reset_count: int = 0
    cp_state: int = int(ChangepointState.CALM)
    # Hot-pluggable luteal-phase NIG sub-state (5)
    luteal_mu: float = LUTEAL_MU_INIT
    luteal_kappa: float = LUTEAL_KAPPA_INIT
    luteal_alpha: float = LUTEAL_ALPHA_INIT
    luteal_beta: float = LUTEAL_BETA_INIT
    luteal_anchored_count: int = 0
    # Ring buffer (<= 12)
    recent_log_cycles: tuple[float, ...] = ()

    @classmethod
    def initial(
        cls,
        age: Optional[float] = None,
        *,
        interpolate_prior: bool = True,
    ) -> AdaptiveModelState:
        prior = lookup_age_prior(age, interpolate=interpolate_prior)
        age_bucket = None if age is None or not math.isfinite(age) else int(math.floor(age))
        return cls(
            schema_version=2,
            age_bucket_used=age_bucket,
            mu0=prior.mu0,
            kappa0=prior.kappa0,
            alpha0=prior.alpha0,
            beta0=prior.beta0,
            x_bar=prior.mu0,
            cp_xbar=prior.mu0,
        )

    @property
    def posterior(self) -> LogNigPosterior:
        return compute_posterior(
            mu0=self.mu0,
            kappa0=self.kappa0,
            alpha0=self.alpha0,
            beta0=self.beta0,
            w1=self.w1,
            w2=self.w2,
            x_bar=self.x_bar,
            m2=self.m2,
        )

    @property
    def mu_n(self) -> float:
        return self.posterior.mu_n

    @property
    def kappa_n(self) -> float:
        return self.posterior.kappa_n

    @property
    def alpha_n(self) -> float:
        return self.posterior.alpha_n

    @property
    def beta_n(self) -> float:
        return self.posterior.beta_n

    @property
    def s_scale(self) -> float:
        return self.posterior.s_scale

    @property
    def predictive_log_sd(self) -> float:
        return self.posterior.s_pred

    @property
    def sigma_post(self) -> float:
        return self.posterior.sigma_post

    @property
    def n_kish(self) -> float:
        return self.posterior.n_kish

    @property
    def n_eff(self) -> float:
        return self.posterior.n_kish

    @property
    def ml_hermite_gate(self) -> float:
        return hermite_smoothstep(self.n_kish, low=2.0, high=7.0)

    @property
    def luteal_expected_sd(self) -> float:
        """Expected within-person luteal SD sqrt(beta / max(alpha - 1, 0.5)) (prior = 2.40d)."""
        return math.sqrt(self.luteal_beta / max(self.luteal_alpha - 1.0, 0.5))

    @property
    def luteal_predictive_sd(self) -> float:
        """Marginal Student-t predictive luteal SD (spec §3.3; G-V2-06 -> 2.03d after 3 obs)."""
        k = max(self.luteal_kappa, 1e-12)
        a_denom = max(self.luteal_alpha - 1.0, 0.5)
        return math.sqrt(self.luteal_beta * (k + 1.0) / (a_denom * k))

    def skip_prior_probs(self, *, active_mid_cycle_log: bool = False) -> tuple[float, ...]:
        return skip_prior_probs(
            self.skip_alpha,
            self.skip_beta,
            active_mid_cycle_log=active_mid_cycle_log,
        )

    def base_student_t_quantiles(
        self,
        taus: Sequence[float] = (0.10, 0.50, 0.90),
    ) -> tuple[float, ...]:
        post = self.posterior
        return student_t_quantiles(post.mu_n, post.s_scale, post.nu_n, taus=taus)

    def to_json_dict(self) -> dict[str, Any]:
        """Compact canonical dict (28 scalars + ring buffer <= 12)."""
        return {
            "v": self.schema_version,
            "ab": self.age_bucket_used,
            "lp": self.last_processed_start_iso,
            "mu0": self.mu0,
            "k0": self.kappa0,
            "a0": self.alpha0,
            "b0": self.beta0,
            "w1": self.w1,
            "w2": self.w2,
            "xb": self.x_bar,
            "m2": self.m2,
            "vc": self.valid_count,
            "sa": self.skip_alpha,
            "sb": self.skip_beta,
            "cn": self.cp_n,
            "cx": self.cp_xbar,
            "cm": self.cp_m2,
            "cp": self.cp_s_pos,
            "cg": self.cp_s_neg,
            "cv": self.cp_s_var,
            "cc": self.cp_cooldown,
            "cr": self.cp_reset_count,
            "cs": self.cp_state,
            "lm": self.luteal_mu,
            "lk": self.luteal_kappa,
            "la": self.luteal_alpha,
            "lb": self.luteal_beta,
            "lc": self.luteal_anchored_count,
            "rl": list(self.recent_log_cycles),
        }

    def to_json(self) -> str:
        """Deterministic compact JSON string guaranteed < 1 KB even at full 12-cycle buffer."""
        return json.dumps(self.to_json_dict(), separators=(",", ":"), sort_keys=False)

    @classmethod
    def from_json(cls, payload: str) -> AdaptiveModelState:
        d = json.loads(payload)
        return cls(
            schema_version=int(d["v"]),
            age_bucket_used=d["ab"],
            last_processed_start_iso=d["lp"],
            mu0=float(d["mu0"]),
            kappa0=float(d["k0"]),
            alpha0=float(d["a0"]),
            beta0=float(d["b0"]),
            w1=float(d["w1"]),
            w2=float(d["w2"]),
            x_bar=float(d["xb"]),
            m2=float(d["m2"]),
            valid_count=int(d["vc"]),
            skip_alpha=float(d["sa"]),
            skip_beta=float(d["sb"]),
            cp_n=int(d["cn"]),
            cp_xbar=float(d["cx"]),
            cp_m2=float(d["cm"]),
            cp_s_pos=float(d["cp"]),
            cp_s_neg=float(d["cg"]),
            cp_s_var=float(d["cv"]),
            cp_cooldown=int(d["cc"]),
            cp_reset_count=int(d["cr"]),
            cp_state=int(d["cs"]),
            luteal_mu=float(d["lm"]),
            luteal_kappa=float(d["lk"]),
            luteal_alpha=float(d["la"]),
            luteal_beta=float(d["lb"]),
            luteal_anchored_count=int(d["lc"]),
            recent_log_cycles=tuple(float(v) for v in d["rl"]),
        )


def update_luteal_nig(
    state: AdaptiveModelState,
    observed_luteal_days: float,
    anchor_weight: float,
    *,
    decay: float = LUTEAL_DECAY,
) -> tuple[float, float, float, float, int]:
    """Discounted conjugate NIG update for the hot-pluggable luteal-phase sub-state."""
    if not (LUTEAL_MIN_DAYS <= observed_luteal_days <= LUTEAL_MAX_DAYS) or anchor_weight <= 0.0:
        return (
            state.luteal_mu,
            state.luteal_kappa,
            state.luteal_alpha,
            state.luteal_beta,
            state.luteal_anchored_count,
        )
    k_prev = LUTEAL_KAPPA_INIT + decay * (state.luteal_kappa - LUTEAL_KAPPA_INIT)
    a_prev = LUTEAL_ALPHA_INIT + decay * (state.luteal_alpha - LUTEAL_ALPHA_INIT)
    b_prev = LUTEAL_BETA_INIT + decay * (state.luteal_beta - LUTEAL_BETA_INIT)
    k_new = k_prev + anchor_weight
    diff = observed_luteal_days - state.luteal_mu
    mu_new = (k_prev * state.luteal_mu + anchor_weight * observed_luteal_days) / k_new
    a_new = a_prev + 0.5 * anchor_weight
    b_new = b_prev + 0.5 * (k_prev * anchor_weight / k_new) * diff * diff
    return mu_new, k_new, a_new, b_new, state.luteal_anchored_count + 1


@dataclass(frozen=True)
class AdaptiveIngestResult:
    state: AdaptiveModelState
    p1_responsibility: float
    mean_weight_applied: float
    var_weight_applied: float
    changepoint_triggered: bool
    ignored: bool = False


@dataclass(frozen=True)
class AdaptivePredictionSnapshot:
    # Unified 80% target quantiles (Conflict #4)
    q10: float
    q50: float
    q90: float
    # Asymmetric 80% default CQR-r head alignment (alpha_lo=0.12, alpha_hi=0.08)
    q12: float
    q92: float
    # Spec §5.2 70% reference quantiles for G-V2-01..05 golden checks
    q15: float
    q85: float
    sigma_post: float
    s_pred_log: float
    n_eff: float
    ml_gate_g: float
    p_single_cycle: float
    p_missed_cycle: float
    should_prompt_skip_check: bool
    ovulation_window: Optional[OvulationWindowResult]
    is_anchored: bool = False
    anchor_source: Optional[str] = None


def compute_conservative_ovulation_window(
    *,
    q50: float,
    q85: float,
    sigma_log: float,
    n_kish: float,
    current_cycle_day: int,
    expected_bleed_days: int,
    cp_state: int,
) -> OvulationWindowResult:
    """Bull/Prior follicular-luteal variance decomposition (spec §3.1)."""
    mu_l = min(max(12.4 + 0.04 * (q50 - 29.3), 11.0), 13.2)
    o_hat = q50 - mu_l
    sigma_c = q50 * math.sqrt(max(0.0, math.expm1(sigma_log * sigma_log)))
    sigma_l_unobs = 2.4
    rho_cl = 0.30
    sigma_o = math.sqrt(max(1.0, sigma_c * sigma_c + sigma_l_unobs * sigma_l_unobs - 2.0 * rho_cl * sigma_c * sigma_l_unobs))
    wide_lo = o_hat - 1.2815515655446004 * sigma_o
    wide_hi = o_hat + 1.2815515655446004 * sigma_o

    if sigma_o > 5.5 or cp_state == int(ChangepointState.SOFT_RESET) or current_cycle_day > q85:
        return OvulationWindowResult(
            tier=OvulationConfidenceTier.SUPPRESSED_IRREGULAR,
            ovulation_day_offset=None,
            window_start_offset=None,
            window_end_offset=None,
            sigma_o=sigma_o,
            confidence=0.0,
            wide_80_lo=wide_lo,
            wide_80_hi=wide_hi,
        )

    o_round = round_half_even(o_hat)
    start = max(expected_bleed_days + 1, o_round - 3)
    end = min(round_half_even(q50) - 7, o_round + 3)
    if end < start:
        start = o_round
        end = o_round
    p_cov = norm_cdf((end + 0.5 - o_hat) / sigma_o) - norm_cdf((start - 0.5 - o_hat) / sigma_o)
    conf = min(0.85, max(0.0, p_cov))
    tier = (
        OvulationConfidenceTier.MODERATE_CALENDAR
        if (sigma_o <= 3.5 and n_kish >= 3.0)
        else OvulationConfidenceTier.LOW_CONFIDENCE_WIDE
    )
    return OvulationWindowResult(
        tier=tier,
        ovulation_day_offset=o_hat,
        window_start_offset=float(start),
        window_end_offset=float(end),
        sigma_o=sigma_o,
        confidence=conf,
        wide_80_lo=wide_lo,
        wide_80_hi=wide_hi,
    )


class AdaptiveEngine:
    """Pure closed-form `statistical_adaptive_v2` online engine."""

    engine_id: str = "statistical_adaptive_v2"

    def ingest_cycle(
        self,
        state: AdaptiveModelState,
        y_days: float,
        *,
        is_anomalous: bool = False,
        cycle_start_iso: Optional[str] = None,
        observed_luteal_days: Optional[float] = None,
        anchor_weight: float = 0.0,
        gamma: float = GAMMA,
        c_var_fisher: float = C_VAR_FISHER,
    ) -> AdaptiveIngestResult:
        """Single-step O(1) closed-form state update."""
        if is_anomalous or not math.isfinite(y_days) or y_days < MIN_CYCLE_DAYS or y_days > MAX_CYCLE_DAYS:
            return AdaptiveIngestResult(
                state=state,
                p1_responsibility=0.0,
                mean_weight_applied=0.0,
                var_weight_applied=0.0,
                changepoint_triggered=False,
                ignored=True,
            )

        x = math.log(y_days)
        post = state.posterior
        s_pred = max(post.s_pred, S_PRED_FLOOR)

        # Step 1: SkipTrack Fenton-Wilkinson soft attribution P(c=1 | y_days)
        if state.valid_count >= 2:
            p1, _ = completed_cycle_p1(x, post.mu_n, s_pred, state.skip_prior_probs())
        else:
            p1 = 1.0

        skip_a = state.skip_alpha
        skip_b = state.skip_beta
        if state.valid_count >= 3:
            skip_a, skip_b = update_skip_beta(skip_a, skip_b, p1)

        # Step 2: SkipTrack-decoupled Hawkins (1987) dual-channel CUSUM
        cp = hawkins_cusum_step(
            x=x,
            p1=p1,
            cp_n=state.cp_n,
            cp_xbar=state.cp_xbar,
            cp_m2=state.cp_m2,
            cp_s_pos=state.cp_s_pos,
            cp_s_neg=state.cp_s_neg,
            cp_s_var=state.cp_s_var,
            cp_cooldown=state.cp_cooldown,
            cp_reset_count=state.cp_reset_count,
            cp_state=state.cp_state,
            recent_log_cycles=state.recent_log_cycles,
        )

        w1 = state.w1
        w2 = state.w2
        m2 = state.m2
        if cp.triggered:
            w1 *= RHO_RESET
            w2 *= RHO_RESET * RHO_RESET
            m2 *= RHO_RESET
            r_m = 1.0
            r_v = 1.0
        else:
            r_m, r_v = huber_weights(x, post.mu_n, s_pred, p1)

        # Step 3: Cancellation-free discounted Welford update
        w1_new, w2_new, x_bar_new, m2_new = welford_step(
            w1=w1,
            w2=w2,
            x_bar=state.x_bar,
            m2=m2,
            mu0=state.mu0,
            x=x,
            r_m=r_m,
            r_v=r_v,
            gamma=gamma,
            c_var=c_var_fisher,
        )

        # Step 4: Optional luteal-phase NIG online learning
        if observed_luteal_days is not None and anchor_weight > 0.0:
            l_mu, l_k, l_a, l_b, l_cnt = update_luteal_nig(
                state,
                observed_luteal_days,
                anchor_weight,
            )
        else:
            l_mu = state.luteal_mu
            l_k = state.luteal_kappa
            l_a = state.luteal_alpha
            l_b = state.luteal_beta
            l_cnt = state.luteal_anchored_count

        # Update ring buffer (<= 12, high-responsibility cycles only)
        next_recent = list(state.recent_log_cycles)
        if p1 >= 0.50:
            next_recent.append(x)
            if len(next_recent) > RECENT_BUFFER_MAX:
                next_recent = next_recent[-RECENT_BUFFER_MAX:]

        new_state = replace(
            state,
            last_processed_start_iso=cycle_start_iso if cycle_start_iso is not None else state.last_processed_start_iso,
            w1=w1_new,
            w2=w2_new,
            x_bar=x_bar_new,
            m2=m2_new,
            valid_count=state.valid_count + 1,
            skip_alpha=skip_a,
            skip_beta=skip_b,
            cp_n=cp.cp_n,
            cp_xbar=cp.cp_xbar,
            cp_m2=cp.cp_m2,
            cp_s_pos=cp.cp_s_pos,
            cp_s_neg=cp.cp_s_neg,
            cp_s_var=cp.cp_s_var,
            cp_cooldown=cp.cp_cooldown,
            cp_reset_count=cp.cp_reset_count,
            cp_state=int(cp.cp_state),
            luteal_mu=l_mu,
            luteal_kappa=l_k,
            luteal_alpha=l_a,
            luteal_beta=l_b,
            luteal_anchored_count=l_cnt,
            recent_log_cycles=tuple(next_recent),
        )
        return AdaptiveIngestResult(
            state=new_state,
            p1_responsibility=p1,
            mean_weight_applied=r_m,
            var_weight_applied=r_v,
            changepoint_triggered=cp.triggered,
        )

    def replay_cycles(
        self,
        cycles: Sequence[float | tuple[float, bool] | tuple[float, bool, Optional[float], float]],
        *,
        age: Optional[float] = None,
        interpolate_prior: bool = True,
        cycle_starts_iso: Optional[Sequence[Optional[str]]] = None,
    ) -> AdaptiveModelState:
        """Deterministic full replay from initial prior."""
        state = AdaptiveModelState.initial(age, interpolate_prior=interpolate_prior)
        for idx, item in enumerate(cycles):
            start_iso = cycle_starts_iso[idx] if cycle_starts_iso is not None else None
            if isinstance(item, tuple):
                if len(item) == 2:
                    y_val, is_anom = item
                    obs_lut, a_wt = None, 0.0
                else:
                    y_val, is_anom, obs_lut, a_wt = item
            else:
                y_val, is_anom, obs_lut, a_wt = item, False, None, 0.0
            state = self.ingest_cycle(
                state,
                float(y_val),
                is_anomalous=bool(is_anom),
                cycle_start_iso=start_iso,
                observed_luteal_days=obs_lut,
                anchor_weight=a_wt,
            ).state
        return state

    def predict_as_of_day(
        self,
        state: AdaptiveModelState,
        *,
        current_cycle_day: int = 1,
        expected_bleed_days: int = 5,
        user_pinned_single_cycle: bool = False,
        has_active_mid_cycle_log: bool = False,
        anchor: Optional[OvulationAnchor] = None,
    ) -> AdaptivePredictionSnapshot:
        """Day-by-day conditional inference returning aligned 80% & 70% quantiles."""
        post = state.posterior
        s_pred = max(post.s_pred, S_PRED_FLOOR)
        n_eff = post.n_kish
        g = hermite_smoothstep(n_eff, low=2.0, high=7.0)

        if anchor is not None:
            l_mu = state.luteal_mu
            l_sd = state.luteal_predictive_sd
            rem_sd = math.sqrt(anchor.error_sd * anchor.error_sd + l_sd * l_sd)
            q50 = anchor.ovulation_day_offset + l_mu
            z10 = 1.2815515655446004
            z12 = 1.1749867920660904
            z15 = 1.0364333894937898
            z08 = 1.4050715603096329
            ov = OvulationWindowResult(
                tier=OvulationConfidenceTier.ANCHORED,
                ovulation_day_offset=anchor.ovulation_day_offset,
                window_start_offset=anchor.ovulation_day_offset - 1.0,
                window_end_offset=anchor.ovulation_day_offset + 1.0,
                sigma_o=anchor.error_sd,
                confidence=0.85,
                wide_80_lo=q50 - z10 * rem_sd,
                wide_80_hi=q50 + z10 * rem_sd,
            )
            return AdaptivePredictionSnapshot(
                q10=max(current_cycle_day + 0.5, q50 - z10 * rem_sd),
                q50=q50,
                q90=q50 + z10 * rem_sd,
                q12=max(current_cycle_day + 0.5, q50 - z12 * rem_sd),
                q92=q50 + z08 * rem_sd,
                q15=max(current_cycle_day + 0.5, q50 - z15 * rem_sd),
                q85=q50 + z15 * rem_sd,
                sigma_post=post.sigma_post,
                s_pred_log=s_pred,
                n_eff=n_eff,
                ml_gate_g=g,
                p_single_cycle=1.0,
                p_missed_cycle=0.0,
                should_prompt_skip_check=False,
                ovulation_window=ov,
                is_anchored=True,
                anchor_source=anchor.source_tag,
            )

        taus = (0.10, 0.12, 0.15, 0.50, 0.85, 0.90, 0.92)
        base_q = student_t_quantiles(post.mu_n, post.s_scale, post.nu_n, taus=taus)
        base_q50 = base_q[3]
        base_q85 = base_q[4]

        if current_cycle_day >= 15:
            pi_vec = (1.0, 0.0, 0.0) if user_pinned_single_cycle else state.skip_prior_probs(
                active_mid_cycle_log=has_active_mid_cycle_log,
            )
            cond = day_by_day_update(
                float(current_cycle_day),
                post.mu_n,
                s_pred,
                pi_vec,
                taus=taus,
            )
            q10, q12, q15, q50, q85, q90, q92 = cond.quantiles
            p1 = cond.p1
            p_missed = cond.p_missed
        else:
            q10, q12, q15, q50, q85, q90, q92 = base_q
            p1 = 1.0
            p_missed = 0.0

        ov = compute_conservative_ovulation_window(
            q50=base_q50,
            q85=base_q85,
            sigma_log=s_pred,
            n_kish=n_eff,
            current_cycle_day=current_cycle_day,
            expected_bleed_days=expected_bleed_days,
            cp_state=state.cp_state,
        )

        return AdaptivePredictionSnapshot(
            q10=q10,
            q50=q50,
            q90=q90,
            q12=q12,
            q92=q92,
            q15=q15,
            q85=q85,
            sigma_post=post.sigma_post,
            s_pred_log=s_pred,
            n_eff=n_eff,
            ml_gate_g=g,
            p_single_cycle=p1,
            p_missed_cycle=p_missed,
            should_prompt_skip_check=(not user_pinned_single_cycle and current_cycle_day > base_q85 and p_missed >= 0.75),
            ovulation_window=ov,
        )


def _clip(v: float, lo: float, hi: float) -> float:
    return min(max(v, lo), hi)


def extract_features_v1(
    past_legal_cycles: Sequence[float],
    state: AdaptiveModelState,
    age_years: Optional[float] = None,
) -> dict[str, float]:
    """7-dim causal feature contract matching Blueprint §2.2 & Conflict Resolution #1.

    Strictly uses only `past_legal_cycles` (`cycles[:t-1]`).
    `stat.cld_med` is `median(|y_k - y_{k-1}|)` (variability family, NOT cycle median!).
    """
    n = len(past_legal_cycles)
    mu_stat = math.exp(state.mu_n)

    # Slot 0: stat.lag1_dev
    lag1_dev = _clip(past_legal_cycles[-1] - mu_stat, -15.0, 20.0) if n >= 1 else math.nan

    # Slot 1: stat.sd_raw_eb — mildly Winsorized ([-20, +25] around past median) SD with df=1.5 EB shrinkage
    prior_sd = math.exp(state.mu0) * math.sqrt(max(0.0, math.expm1(state.beta0 / max(state.alpha0 - 1.0, 0.5))))
    if n >= 2:
        med = float(statistics.median(past_legal_cycles))
        wins = [_clip(y, med - 20.0, med + 25.0) for y in past_legal_cycles]
        mean_w = sum(wins) / n
        ss = sum((y - mean_w) ** 2 for y in wins)
        df_prior = 1.5
        df_data = n - 1
        var_eb = (df_prior * prior_sd * prior_sd + ss) / (df_prior + df_data)
        sd_raw_eb = _clip(math.sqrt(var_eb), 0.5, 25.0)
    else:
        sd_raw_eb = math.nan

    # Slot 2: stat.cld_med — median(|y_k - y_{k-1}|) (Conflict #1)
    if n >= 2:
        abs_diffs = [abs(past_legal_cycles[i] - past_legal_cycles[i - 1]) for i in range(1, n)]
        cld_med = _clip(float(statistics.median(abs_diffs)), 0.0, 30.0)
    else:
        cld_med = math.nan

    # Slot 3: stat.n_eff — Kish effective sample size W1^2 / W2
    n_eff = _clip(state.n_kish, 0.0, 20.0)

    # Slot 4: stat.anom_rate — strictly causal anomaly fraction |y_k - med_past_k| > 14
    if n >= 3:
        anom = 0
        for i in range(2, n):
            past_med = float(statistics.median(past_legal_cycles[:i]))
            if abs(past_legal_cycles[i] - past_med) > 14.0:
                anom += 1
        anom_rate = _clip(anom / n, 0.0, 1.0)
    elif n >= 1:
        anom_rate = 0.0
    else:
        anom_rate = math.nan

    # Slots 5 & 6: profile.age_years & profile.age_is_missing
    age_valid = age_years is not None and math.isfinite(age_years)
    age_val = _clip(float(age_years), 12.0, 60.0) if age_valid else math.nan
    age_missing = 0.0 if age_valid else 1.0

    return {
        "stat.lag1_dev": lag1_dev,
        "stat.sd_raw_eb": sd_raw_eb,
        "stat.cld_med": cld_med,
        "stat.n_eff": n_eff,
        "stat.anom_rate": anom_rate,
        "profile.age_years": age_val,
        "profile.age_is_missing": age_missing,
    }
