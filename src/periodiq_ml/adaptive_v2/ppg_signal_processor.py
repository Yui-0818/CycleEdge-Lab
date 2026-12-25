# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Zero-dependency pure-math rear-camera + flash finger PPG processor.

Designed for 1:1 bit-for-bit port to pure Dart (uses stdlib `math` only).
Processes 30 fps / 15–30s red-channel luminance traces through:
1. Clipping/saturation & flatline validation
2. DC & linear trend removal (moving-mean + OLS line detrend)
3. Zero-phase 2nd-order Butterworth bandpass filter (`0.65–3.0 Hz`, 39–180 BPM)
4. Normalized autocorrelation peak detection + parabolic sub-sample interpolation
5. Multi-factor Signal Quality Index (`sqi in [0.0, 1.0]`)
6. Strict Fail-Closed gate: accept ONLY if `sqi >= 0.75` and `40.0 <= bpm <= 110.0`
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

DEFAULT_FS_HZ: float = 30.0
BP_LOW_HZ: float = 0.65   # 39 BPM
BP_HIGH_HZ: float = 3.00  # 180 BPM
SQI_ACCEPT_THRESHOLD: float = 0.75
MIN_ACCEPTED_BPM: float = 40.0
MAX_ACCEPTED_BPM: float = 110.0
SEARCH_MIN_BPM: float = 40.0
SEARCH_MAX_BPM: float = 180.0
MIN_DURATION_SEC: float = 5.0
MIN_SIGNAL_STD: float = 1e-4


@dataclass(frozen=True)
class BiquadCoeffs:
    b0: float
    b1: float
    b2: float
    a1: float
    a2: float


@dataclass(frozen=True)
class PpgProcessResult:
    """Immutable output of processing one rear-camera PPG trace."""

    bpm: Optional[float]
    sqi: float
    accepted: bool
    reject_reason: Optional[str]
    periodicity_score: float
    snr_db: float
    snr_score: float
    clip_fraction: float
    stability_score: float
    n_samples: int
    fs_hz: float


def _clip01(value: float) -> float:
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return value


def _butterworth_lowpass_2(fc_hz: float, fs_hz: float) -> BiquadCoeffs:
    k = math.tan(math.pi * fc_hz / fs_hz)
    q = 1.0 / math.sqrt(2.0)
    k2 = k * k
    norm = 1.0 / (1.0 + k / q + k2)
    b0 = k2 * norm
    b1 = 2.0 * b0
    b2 = b0
    a1 = 2.0 * (k2 - 1.0) * norm
    a2 = (1.0 - k / q + k2) * norm
    return BiquadCoeffs(b0=b0, b1=b1, b2=b2, a1=a1, a2=a2)


def _butterworth_highpass_2(fc_hz: float, fs_hz: float) -> BiquadCoeffs:
    k = math.tan(math.pi * fc_hz / fs_hz)
    q = 1.0 / math.sqrt(2.0)
    k2 = k * k
    norm = 1.0 / (1.0 + k / q + k2)
    b0 = norm
    b1 = -2.0 * norm
    b2 = norm
    a1 = 2.0 * (k2 - 1.0) * norm
    a2 = (1.0 - k / q + k2) * norm
    return BiquadCoeffs(b0=b0, b1=b1, b2=b2, a1=a1, a2=a2)


def _apply_biquad(x: Sequence[float], c: BiquadCoeffs) -> list[float]:
    n = len(x)
    out = [0.0] * n
    x1 = 0.0
    x2 = 0.0
    y1 = 0.0
    y2 = 0.0
    for i in range(n):
        x0 = x[i]
        y0 = c.b0 * x0 + c.b1 * x1 + c.b2 * x2 - c.a1 * y1 - c.a2 * y2
        out[i] = y0
        x2 = x1
        x1 = x0
        y2 = y1
        y1 = y0
    return out


def _filtfilt_biquad(x: Sequence[float], c: BiquadCoeffs, pad_len: int) -> list[float]:
    """Zero-phase forward-backward biquad filtering with odd-reflected edge padding."""
    n = len(x)
    p = min(pad_len, n - 1)
    if p <= 0:
        fwd = _apply_biquad(x, c)
        rev = _apply_biquad(list(reversed(fwd)), c)
        return list(reversed(rev))

    left_edge = x[0]
    right_edge = x[-1]
    padded = (
        [2.0 * left_edge - x[p - i] for i in range(p)]
        + list(x)
        + [2.0 * right_edge - x[n - 2 - i] for i in range(p)]
    )
    fwd = _apply_biquad(padded, c)
    bwd = _apply_biquad(list(reversed(fwd)), c)
    core = list(reversed(bwd))
    return core[p : p + n]


def detrend_dc_and_linear(samples: Sequence[float], fs_hz: float = DEFAULT_FS_HZ) -> list[float]:
    """Removes linear trend and slow DC drift (1.0 s centered moving average)."""
    n = len(samples)
    if n < 2:
        return [0.0] * n

    # 1. Ordinary least-squares linear detrend
    mean_x = 0.5 * (n - 1)
    mean_y = sum(samples) / n
    num = 0.0
    den = 0.0
    for i in range(n):
        dx = i - mean_x
        num += dx * (samples[i] - mean_y)
        den += dx * dx
    slope = num / den if den > 0.0 else 0.0
    intercept = mean_y - slope * mean_x
    lin = [samples[i] - (intercept + slope * i) for i in range(n)]

    # 2. Moving-mean high-pass (window ~ 1.0 s, odd length)
    win = max(3, int(round(fs_hz)))
    if win % 2 == 0:
        win += 1
    half = win // 2
    # Prefix sum for O(n) exact boxcar mean
    prefix = [0.0] * (n + 1)
    for i in range(n):
        prefix[i + 1] = prefix[i] + lin[i]

    out = [0.0] * n
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        local_mean = (prefix[hi] - prefix[lo]) / (hi - lo)
        out[i] = lin[i] - local_mean
    return out


def bandpass_filter_ppg(
    samples: Sequence[float],
    fs_hz: float = DEFAULT_FS_HZ,
    *,
    low_hz: float = BP_LOW_HZ,
    high_hz: float = BP_HIGH_HZ,
) -> list[float]:
    """Applies zero-phase 2nd-order Butterworth bandpass (`0.65–3.0 Hz`)."""
    nyq = 0.5 * fs_hz
    hi = min(high_hz, nyq * 0.90)
    lo = min(low_hz, hi * 0.5)
    hp = _butterworth_highpass_2(lo, fs_hz)
    lp = _butterworth_lowpass_2(hi, fs_hz)
    pad = min(int(round(fs_hz * 1.5)), max(0, len(samples) - 1))
    tmp = _filtfilt_biquad(samples, hp, pad)
    return _filtfilt_biquad(tmp, lp, pad)


def _normalized_autocorr_at_lag(x: Sequence[float], lag: int) -> float:
    n = len(x)
    m = n - lag
    if m <= 2:
        return 0.0
    s_xy = 0.0
    s_xx = 0.0
    s_yy = 0.0
    for i in range(m):
        a = x[i]
        b = x[i + lag]
        s_xy += a * b
        s_xx += a * a
        s_yy += b * b
    denom = math.sqrt(s_xx * s_yy)
    if denom <= 1e-18:
        return 0.0
    return s_xy / denom


def _goertzel_power(x: Sequence[float], freq_hz: float, fs_hz: float) -> float:
    """Single-bin DFT power via Goertzel's recurrence with Hann window."""
    n = len(x)
    if n < 4:
        return 0.0
    omega = 2.0 * math.pi * freq_hz / fs_hz
    coeff = 2.0 * math.cos(omega)
    s_prev = 0.0
    s_prev2 = 0.0
    win_norm = 0.0
    inv_nm1 = 1.0 / (n - 1)
    for i in range(n):
        w = 0.5 * (1.0 - math.cos(2.0 * math.pi * i * inv_nm1))
        win_norm += w * w
        s = x[i] * w + coeff * s_prev - s_prev2
        s_prev2 = s_prev
        s_prev = s
    power = s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2
    return max(0.0, power) / max(win_norm, 1e-12)


def _estimate_snr_db(detrended: Sequence[float], fs_hz: float, peak_hz: Optional[float]) -> float:
    """Computes in-band vs out-of-band SNR (dB) on the DC-removed signal."""
    nyq = 0.5 * fs_hz
    if peak_hz is not None and BP_LOW_HZ <= peak_hz <= BP_HIGH_HZ:
        # Concentrate signal power around fundamental +/- 0.25 Hz and 2nd harmonic +/- 0.25 Hz
        sig_freqs: list[float] = []
        for df in (-0.20, -0.10, 0.0, 0.10, 0.20):
            f1 = peak_hz + df
            if BP_LOW_HZ <= f1 <= min(BP_HIGH_HZ, nyq * 0.90):
                sig_freqs.append(f1)
            f2 = 2.0 * peak_hz + df
            if BP_LOW_HZ <= f2 <= min(4.5, nyq * 0.90):
                sig_freqs.append(f2)
        sig_pow = sum(_goertzel_power(detrended, f, fs_hz) for f in sig_freqs) / max(1, len(sig_freqs))
    else:
        in_freqs = [BP_LOW_HZ + 0.15 * k for k in range(int((min(BP_HIGH_HZ, nyq * 0.90) - BP_LOW_HZ) / 0.15) + 1)]
        sig_pow = max((_goertzel_power(detrended, f, fs_hz) for f in in_freqs), default=0.0)

    # Out-of-band noise frequencies: low drift (0.20..0.55 Hz) + high noise (3.4..min(9.0, 0.9*nyq))
    noise_freqs: list[float] = []
    f = 0.20
    while f <= 0.55:
        noise_freqs.append(f)
        f += 0.10
    f = 3.40
    hi_lim = min(9.0, nyq * 0.90)
    while f <= hi_lim:
        noise_freqs.append(f)
        f += 0.35
    # Also add non-harmonic in-band noise bins far from peak_hz so broadband white noise lowers SNR
    if peak_hz is not None:
        f = BP_LOW_HZ
        while f <= min(BP_HIGH_HZ, nyq * 0.90):
            if abs(f - peak_hz) > 0.35 and abs(f - 2.0 * peak_hz) > 0.35:
                noise_freqs.append(f)
            f += 0.20

    if not noise_freqs:
        return 0.0
    noise_pow = sum(_goertzel_power(detrended, fn, fs_hz) for fn in noise_freqs) / len(noise_freqs)
    if noise_pow <= 1e-18:
        return 30.0 if sig_pow > 1e-18 else -20.0
    if sig_pow <= 1e-18:
        return -20.0
    return max(-20.0, min(30.0, 10.0 * math.log10(sig_pow / noise_pow)))


def _compute_clip_fraction(
    samples: Sequence[float],
    *,
    clip_low: Optional[float] = None,
    clip_high: Optional[float] = None,
) -> float:
    """Fraction of samples pinned at sensor saturation floor/ceiling."""
    n = len(samples)
    if n == 0:
        return 1.0
    s_min = min(samples)
    s_max = max(samples)
    if clip_low is None or clip_high is None:
        # Auto-detect 8-bit [0, 255] vs normalized [0, 1] red-channel range
        if s_max > 1.5 or s_min < -0.1:
            lo = 1.0 if clip_low is None else clip_low
            hi = 254.0 if clip_high is None else clip_high
        else:
            lo = 0.004 if clip_low is None else clip_low
            hi = 0.996 if clip_high is None else clip_high
    else:
        lo = clip_low
        hi = clip_high
    clipped = sum(1 for v in samples if v <= lo or v >= hi)
    return clipped / n


def _compute_stability_score(filtered: Sequence[float], fs_hz: float) -> float:
    """Evaluates envelope amplitude stability across 1.5 s windows & detects motion spikes."""
    n = len(filtered)
    win = max(6, int(round(fs_hz * 1.5)))
    n_win = n // win
    if n_win < 2:
        return 0.5
    rms_vals: list[float] = []
    for k in range(n_win):
        seg = filtered[k * win : (k + 1) * win]
        rms_vals.append(math.sqrt(sum(v * v for v in seg) / len(seg)))
    mean_rms = sum(rms_vals) / len(rms_vals)
    if mean_rms <= 1e-12:
        return 0.0
    var_rms = sum((r - mean_rms) ** 2 for r in rms_vals) / len(rms_vals)
    cv = math.sqrt(var_rms) / mean_rms

    # Also detect sharp isolated spikes relative to overall RMS
    max_abs = max(abs(v) for v in filtered)
    overall_rms = math.sqrt(sum(v * v for v in filtered) / n)
    crest = max_abs / max(overall_rms, 1e-12)
    # Clean sinusoidal/dicrotic PPG crest factor is ~1.4–2.2; motion spikes push crest > 3.5
    cv_score = _clip01(1.0 - max(0.0, cv - 0.12) / 0.55)
    crest_score = _clip01(1.0 - max(0.0, crest - 2.6) / 2.2)
    return min(cv_score, 0.5 * cv_score + 0.5 * crest_score)


def process_ppg_trace(
    samples: Sequence[float],
    fs_hz: float = DEFAULT_FS_HZ,
    *,
    sqi_threshold: float = SQI_ACCEPT_THRESHOLD,
    min_bpm: float = MIN_ACCEPTED_BPM,
    max_bpm: float = MAX_ACCEPTED_BPM,
    clip_low: Optional[float] = None,
    clip_high: Optional[float] = None,
) -> PpgProcessResult:
    """Processes a raw rear-camera + flash red-channel PPG trace with Fail-Closed SQI gate."""
    n = len(samples)
    if fs_hz <= 0.0 or not math.isfinite(fs_hz) or n < max(16, int(round(fs_hz * MIN_DURATION_SEC))):
        return PpgProcessResult(
            bpm=None,
            sqi=0.0,
            accepted=False,
            reject_reason="too_short",
            periodicity_score=0.0,
            snr_db=-20.0,
            snr_score=0.0,
            clip_fraction=1.0 if n == 0 else 0.0,
            stability_score=0.0,
            n_samples=n,
            fs_hz=fs_hz,
        )

    for v in samples:
        if not math.isfinite(v):
            return PpgProcessResult(
                bpm=None,
                sqi=0.0,
                accepted=False,
                reject_reason="non_finite",
                periodicity_score=0.0,
                snr_db=-20.0,
                snr_score=0.0,
                clip_fraction=0.0,
                stability_score=0.0,
                n_samples=n,
                fs_hz=fs_hz,
            )

    mean_raw = sum(samples) / n
    std_raw = math.sqrt(sum((v - mean_raw) ** 2 for v in samples) / n)
    clip_frac = _compute_clip_fraction(samples, clip_low=clip_low, clip_high=clip_high)
    if std_raw < MIN_SIGNAL_STD:
        return PpgProcessResult(
            bpm=None,
            sqi=0.0,
            accepted=False,
            reject_reason="flatline",
            periodicity_score=0.0,
            snr_db=-20.0,
            snr_score=0.0,
            clip_fraction=clip_frac,
            stability_score=0.0,
            n_samples=n,
            fs_hz=fs_hz,
        )

    detrended = detrend_dc_and_linear(samples, fs_hz=fs_hz)
    filtered = bandpass_filter_ppg(detrended, fs_hz=fs_hz, low_hz=BP_LOW_HZ, high_hz=BP_HIGH_HZ)

    # Search autocorrelation lags spanning [40, 180] BPM
    lag_min = max(2, int(math.floor(60.0 * fs_hz / SEARCH_MAX_BPM)))
    lag_max = min(n // 2, int(math.ceil(60.0 * fs_hz / SEARCH_MIN_BPM)))
    if lag_max <= lag_min + 2:
        return PpgProcessResult(
            bpm=None,
            sqi=0.0,
            accepted=False,
            reject_reason="invalid_lag_range",
            periodicity_score=0.0,
            snr_db=-20.0,
            snr_score=0.0,
            clip_fraction=clip_frac,
            stability_score=0.0,
            n_samples=n,
            fs_hz=fs_hz,
        )

    corrs = [_normalized_autocorr_at_lag(filtered, lag) for lag in range(lag_min - 1, lag_max + 2)]
    # Peak picking on interior points
    peaks: list[tuple[int, float]] = []
    for offset in range(1, len(corrs) - 1):
        lag = (lag_min - 1) + offset
        if lag < lag_min or lag > lag_max:
            continue
        c_val = corrs[offset]
        if c_val > corrs[offset - 1] and c_val >= corrs[offset + 1] and c_val > 0.0:
            peaks.append((lag, c_val))

    if peaks:
        best_lag, best_corr = max(peaks, key=lambda p: p[1])
        # Fundamental-preference guard: if half-lag peak exists with >= 0.85 * best_corr, pick it
        for lag_cand, corr_cand in sorted(peaks, key=lambda p: p[0]):
            ratio = best_lag / lag_cand
            if 1.85 <= ratio <= 2.15 and corr_cand >= 0.85 * best_corr:
                best_lag, best_corr = lag_cand, corr_cand
                break

        # Parabolic sub-sample interpolation around best_lag
        idx = best_lag - (lag_min - 1)
        y_l = corrs[idx - 1]
        y_0 = corrs[idx]
        y_r = corrs[idx + 1]
        denom = y_l - 2.0 * y_0 + y_r
        delta = 0.5 * (y_l - y_r) / denom if abs(denom) > 1e-12 else 0.0
        delta = max(-0.5, min(0.5, delta))
        lag_star = best_lag + delta
        bpm: Optional[float] = 60.0 * fs_hz / lag_star if lag_star > 0.0 else None
    else:
        best_corr = 0.0
        bpm = None

    peak_hz = (bpm / 60.0) if (bpm is not None and bpm > 0.0) else None
    snr_db = _estimate_snr_db(detrended, fs_hz, peak_hz)
    periodicity_score = _clip01((best_corr - 0.15) / 0.70)
    snr_score = _clip01((snr_db - 0.0) / 14.0)
    clip_score = _clip01(1.0 - clip_frac / 0.05)
    stability_score = _compute_stability_score(filtered, fs_hz)

    raw_sqi = (
        0.45 * periodicity_score
        + 0.25 * snr_score
        + 0.15 * clip_score
        + 0.15 * stability_score
    )
    # Fail-closed multiplicative penalties when any physical artifact gate fails severely
    if clip_frac > 0.03:
        raw_sqi *= _clip01(1.0 - (clip_frac - 0.03) / 0.07)
    if stability_score < 0.45:
        raw_sqi *= stability_score / 0.45
    if periodicity_score < 0.45:
        raw_sqi *= periodicity_score / 0.45
    sqi = _clip01(raw_sqi)

    reject_reason: Optional[str] = None
    if bpm is None:
        reject_reason = "no_periodic_peak"
    elif clip_frac > 0.05:
        reject_reason = "saturated_clipping"
    elif sqi < sqi_threshold:
        reject_reason = "low_sqi"
    elif not (min_bpm <= bpm <= max_bpm):
        reject_reason = "bpm_out_of_range"

    return PpgProcessResult(
        bpm=bpm,
        sqi=sqi,
        accepted=(reject_reason is None),
        reject_reason=reject_reason,
        periodicity_score=periodicity_score,
        snr_db=snr_db,
        snr_score=snr_score,
        clip_fraction=clip_frac,
        stability_score=stability_score,
        n_samples=n,
        fs_hz=fs_hz,
    )
