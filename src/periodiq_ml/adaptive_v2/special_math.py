# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Zero-dependency pure-math special functions matching the pure Dart reference.

Designed for 1:1 port to `lib/core/special_math.dart` with zero external packages.
All precision targets follow `03_adaptive_algo_spec.md` §2.3 & §5.2:
- `log1p`: rel error <= 1e-15
- `log_normal_sf(z in [-37, 500])`: rel error <= 1e-12
- `lgamma([0.5, 500])`: rel error <= 1e-14
- `log_student_t_sf(nu in [3, 100], t in [-20, 100])`: rel error <= 1e-13
- `norm_inv(p in [1e-12, 1-1e-12])`: rel error <= 1e-14
- `student_t_quantile(p in [0.05, 0.95], nu >= 3)`: abs error <= 1e-10
"""

from __future__ import annotations

import math
from typing import Sequence

SQRT2: float = math.sqrt(2.0)
SQRT_PI: float = math.sqrt(math.pi)
LOG2: float = math.log(2.0)
LOG_PI: float = math.log(math.pi)
LOG_SQRT_2PI: float = 0.5 * math.log(2.0 * math.pi)
INV_SQRT_PI: float = 1.0 / SQRT_PI
LANCZOS_G: float = 7.0
LANCZOS_G_PLUS_HALF: float = 7.5
LOG_SQRT_2PI_LANCZOS: float = math.log(math.sqrt(2.0 * math.pi))

# Cody (1969) Algorithm 715 rational Chebyshev coefficients
_CODY_A: tuple[float, ...] = (
    3.16112374387056560e00,
    1.13864154151050156e02,
    3.77485237685302021e02,
    3.20937758913846947e03,
    1.85777706184603153e-01,
)
_CODY_B: tuple[float, ...] = (
    2.36012909523441209e01,
    2.44024637934444173e02,
    1.28261652607737228e03,
    2.84423683343917062e03,
)
_CODY_C: tuple[float, ...] = (
    5.64188496988670089e-01,
    8.88314979438837594e00,
    6.61191906371416295e01,
    2.98635138197400131e02,
    8.81952221241769090e02,
    1.71204761263407058e03,
    2.05107837782607147e03,
    1.23033935479799725e03,
    2.15311535474403846e-08,
)
_CODY_D: tuple[float, ...] = (
    1.57449261107098347e01,
    1.17693950891312499e02,
    5.37181101862009858e02,
    1.62138957456669019e03,
    3.29079923573345963e03,
    4.36261909014324716e03,
    3.43936767414372164e03,
    1.23033935480374942e03,
)
_CODY_P: tuple[float, ...] = (
    3.05326634961232344e-01,
    3.60344899949804439e-01,
    1.25781726111229246e-01,
    1.60837851487422766e-02,
    6.58749161529837803e-04,
    1.63153871373020978e-02,
)
_CODY_Q: tuple[float, ...] = (
    2.56852019228982242e00,
    1.87295284992346047e00,
    5.27905102951428412e-01,
    6.05183413124413191e-02,
    2.33520497626869185e-03,
)

# Lanczos lgamma (g = 7, 9 terms)
_LANCZOS_P: tuple[float, ...] = (
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
)

# Acklam (2003) inverse normal CDF rational coefficients
_ACKLAM_A: tuple[float, ...] = (
    -3.969683028665376e01,
    2.209460984245205e02,
    -2.759285104469687e02,
    1.383577518672690e02,
    -3.066479806614716e01,
    2.506628277459239e00,
)
_ACKLAM_B: tuple[float, ...] = (
    -5.447609879822406e01,
    1.615858368580409e02,
    -1.556989798598866e02,
    6.680131188771972e01,
    -1.328068155288572e01,
)
_ACKLAM_C: tuple[float, ...] = (
    -7.784894002430293e-03,
    -3.223964580411365e-01,
    -2.400758277161838e00,
    -2.549732539343734e00,
    4.374664141464968e00,
    2.938163982698783e00,
)
_ACKLAM_D: tuple[float, ...] = (
    7.784695709041462e-03,
    3.224671290700398e-01,
    2.445134137142996e00,
    3.754408661907416e00,
)


def log1p(x: float) -> float:
    """Goldberg/Sterbenz cancellation-free log(1 + x) matching Dart spec."""
    if math.isnan(x):
        return math.nan
    if x < -1.0:
        raise ValueError(f"log1p domain error: x={x} < -1")
    if x == -1.0:
        return -math.inf
    if math.isinf(x):
        return math.inf
    if abs(x) < 1e-16:
        return x
    if abs(x) < 0.5:
        u = 1.0 + x
        if u == 1.0:
            return x
        return math.log(u) * (x / (u - 1.0))
    return math.log(1.0 + x)


def calerf(x: float, jint: int) -> float:
    """Cody (1969) Algorithm 715 evaluator: jint=0 -> erf, 1 -> erfc, 2 -> erfcx."""
    if math.isnan(x):
        return math.nan
    y = abs(x)
    if y <= 0.46875:
        ysq = y * y if y > 1.11e-16 else 0.0
        xnum = _CODY_A[4] * ysq
        xden = ysq
        for i in range(3):
            xnum = (xnum + _CODY_A[i]) * ysq
            xden = (xden + _CODY_B[i]) * ysq
        result = x * (xnum + _CODY_A[3]) / (xden + _CODY_B[3])
        if jint != 0:
            result = 1.0 - result
        if jint == 2:
            result = math.exp(ysq) * result
        return result

    if y <= 4.0:
        xnum = _CODY_C[8] * y
        xden = y
        for i in range(7):
            xnum = (xnum + _CODY_C[i]) * y
            xden = (xden + _CODY_D[i]) * y
        result = (xnum + _CODY_C[7]) / (xden + _CODY_D[7])
        if jint != 2:
            ysq = math.floor(y * 16.0) / 16.0
            delta = (y - ysq) * (y + ysq)
            result = math.exp(-ysq * ysq) * math.exp(-delta) * result
    else:
        if math.isinf(y):
            if jint == 0:
                return 1.0 if x > 0.0 else -1.0
            if x > 0.0:
                return 0.0
            return math.inf if jint == 2 else 2.0
        # For very large y, erfcx(y) ~ 1 / (sqrt(pi) * y); avoid 1/y^2 underflow issues.
        if y > 1e150:
            result = INV_SQRT_PI / y
        else:
            ysq = 1.0 / (y * y)
            xnum = _CODY_P[5] * ysq
            xden = ysq
            for i in range(4):
                xnum = (xnum + _CODY_P[i]) * ysq
                xden = (xden + _CODY_Q[i]) * ysq
            result = ysq * (xnum + _CODY_P[4]) / (xden + _CODY_Q[4])
            result = (INV_SQRT_PI - result) / y
        if jint != 2:
            if y > 26.628:
                result = 0.0
            else:
                ysq = math.floor(y * 16.0) / 16.0
                delta = (y - ysq) * (y + ysq)
                result = math.exp(-ysq * ysq) * math.exp(-delta) * result

    if jint == 0:
        result = (0.5 - result) + 0.5
        if x < 0.0:
            result = -result
    elif jint == 1:
        if x < 0.0:
            result = 2.0 - result
    else:
        if x < 0.0:
            if x < -26.628:
                result = math.inf
            else:
                ysq = math.floor(y * 16.0) / 16.0
                delta = (y - ysq) * (y + ysq)
                result = 2.0 * math.exp(ysq * ysq) * math.exp(delta) - result
    return result


def erf(x: float) -> float:
    return calerf(x, 0)


def erfc(x: float) -> float:
    return calerf(x, 1)


def erfcx(x: float) -> float:
    return calerf(x, 2)


def log_normal_sf(z: float) -> float:
    """Log standard normal survival function ln(1 - Phi(z)), accurate on [-37, 500]."""
    if math.isnan(z):
        return math.nan
    if z >= 0.0:
        if math.isinf(z):
            return -math.inf
        return -0.5 * z * z - LOG2 + math.log(erfcx(z / SQRT2))
    if z > -37.0:
        tail = 0.5 * math.exp(-0.5 * z * z) * erfcx(-z / SQRT2)
        return log1p(-tail)
    if z >= -38.5:
        return -0.5 * math.exp(-0.5 * z * z) * erfcx(-z / SQRT2)
    return 0.0


def norm_cdf(z: float) -> float:
    """Standard normal CDF Phi(z) without cancellation in the left tail."""
    if z >= 0.0:
        return 0.5 * (1.0 + erf(z / SQRT2))
    return math.exp(log_normal_sf(-z))


def lgamma(z: float) -> float:
    """Lanczos approximation (g=7, 9 terms) for ln(Gamma(z))."""
    if math.isnan(z):
        return math.nan
    if z < 0.5:
        sin_pz = math.sin(math.pi * z)
        if sin_pz == 0.0:
            return math.inf
        return LOG_PI - math.log(abs(sin_pz)) - lgamma(1.0 - z)
    zm1 = z - 1.0
    x = _LANCZOS_P[0]
    for i in range(1, len(_LANCZOS_P)):
        x += _LANCZOS_P[i] / (zm1 + i)
    t = zm1 + LANCZOS_G_PLUS_HALF
    return LOG_SQRT_2PI_LANCZOS + (zm1 + 0.5) * math.log(t) - t + math.log(x)


def _betacf(a: float, b: float, x: float, max_iter: int = 300, eps: float = 1e-15) -> float:
    """Modified Lentz continued fraction for the regularized incomplete beta function."""
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= eps:
            break
    return h


def log_betainc(a: float, b: float, x: float) -> float:
    """Log regularized incomplete beta function ln(I_x(a, b))."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"log_betainc requires a>0, b>0; got a={a}, b={b}")
    if x < 0.0 or x > 1.0 or math.isnan(x):
        return math.nan
    if x == 0.0:
        return -math.inf
    if x == 1.0:
        return 0.0

    log_bt = lgamma(a + b) - lgamma(a) - lgamma(b) + a * math.log(x) + b * log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        cf = _betacf(a, b, x)
        return log_bt + math.log(cf / a)
    # Complement via symmetry: I_x(a, b) = 1 - I_{1-x}(b, a)
    log_comp = log_bt + math.log(_betacf(b, a, 1.0 - x) / b)
    if log_comp > -37.0:
        return log1p(-math.exp(log_comp))
    if log_comp >= -700.0:
        return -math.exp(log_comp)
    return 0.0


def log_student_t_sf(t: float, nu: float) -> float:
    """Log Student-t survival function ln(P(T >= t)) for T ~ t_nu."""
    if math.isnan(t) or math.isnan(nu) or nu <= 0.0:
        return math.nan
    if t == 0.0:
        return -LOG2
    if math.isinf(t):
        return -math.inf if t > 0.0 else 0.0
    t2 = t * t
    # Use log_betainc on x = nu / (nu + t^2) directly for upper tail when t >= 0.
    x = nu / (nu + t2)
    log_tail = -LOG2 + log_betainc(0.5 * nu, 0.5, x)
    if t > 0.0:
        return log_tail
    if log_tail > -37.0:
        return log1p(-math.exp(log_tail))
    if log_tail >= -700.0:
        return -math.exp(log_tail)
    return 0.0


def student_t_cdf(t: float, nu: float) -> float:
    """Student-t CDF P(T <= t)."""
    return math.exp(log_student_t_sf(-t, nu))


def _norm_inv_lower_tail(p: float) -> float:
    """Acklam (2003) + 1-step cancellation-free erfcx-Halley for 0 < p <= 0.5."""
    p_low = 0.02425
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        num = (((((_ACKLAM_C[0] * q + _ACKLAM_C[1]) * q + _ACKLAM_C[2]) * q + _ACKLAM_C[3]) * q + _ACKLAM_C[4]) * q) + _ACKLAM_C[5]
        den = ((((_ACKLAM_D[0] * q + _ACKLAM_D[1]) * q + _ACKLAM_D[2]) * q + _ACKLAM_D[3]) * q) + 1.0
        z = num / den
    else:
        q = p - 0.5
        r = q * q
        num = (((((_ACKLAM_A[0] * r + _ACKLAM_A[1]) * r + _ACKLAM_A[2]) * r + _ACKLAM_A[3]) * r + _ACKLAM_A[4]) * r + _ACKLAM_A[5]) * q
        den = (((((_ACKLAM_B[0] * r + _ACKLAM_B[1]) * r + _ACKLAM_B[2]) * r + _ACKLAM_B[3]) * r + _ACKLAM_B[4]) * r) + 1.0
        z = num / den

    # Single-step cancellation-free erfcx-Halley refinement in log/ratio domain.
    # For z <= 0, Phi(z) = 0.5 * exp(-z^2/2) * erfcx(-z/sqrt(2)) and
    # phi(z) = (1/sqrt(2*pi)) * exp(-z^2/2), so Phi(z)/phi(z) = sqrt(pi/2) * erfcx(-z/sqrt(2)).
    if z <= 0.0:
        log_phi_z = -0.5 * z * z - LOG2 + math.log(erfcx(-z / SQRT2))
        log_pdf = -0.5 * z * z - LOG_SQRT_2PI
        # Relative error e = (Phi(z) - p) / phi(z)
        if log_phi_z > -700.0 and p > 0.0:
            err = (math.exp(log_phi_z) - p) / math.exp(log_pdf)
        else:
            err = 0.0
        z = z - err / (1.0 + 0.5 * z * err)
    else:
        err = 0.5 * erfc(-z / SQRT2) - p
        u = err * math.sqrt(2.0 * math.pi) * math.exp(0.5 * z * z)
        z = z - u / (1.0 + 0.5 * z * u)
    return z


def norm_inv(p: float) -> float:
    """Inverse standard normal CDF Phi^{-1}(p), symmetric Acklam + erfcx-Halley."""
    if math.isnan(p):
        return math.nan
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return _norm_inv_lower_tail(p)
    return -_norm_inv_lower_tail(1.0 - p)


def _norm_inv_from_log_tail(log_q: float) -> float:
    """Computes -Phi^{-1}(exp(log_q)) >= 0 accurately even when exp(log_q) underflows."""
    if log_q >= -LOG2:
        return -norm_inv(math.exp(log_q))
    if log_q > -700.0:
        return -_norm_inv_lower_tail(math.exp(log_q))
    # Asymptotic Mills-ratio inversion for extreme tails: q ~ phi(z)/z
    w = -2.0 * log_q - math.log(2.0 * math.pi)
    z = math.sqrt(max(w - math.log(max(w, 1.0)), 1.0))
    for _ in range(3):
        f = log_normal_sf(z) - log_q
        fp = -math.exp(-0.5 * z * z - LOG_SQRT_2PI - log_normal_sf(z))
        # f' in log space ~ -z - 1/z (always negative and finite)
        denom = -max(z, 1.0)
        z = max(0.0, z - f / denom)
        _ = fp
    return z


def t_to_normal_score(t: float, nu: float) -> float:
    """Exact Hawkins (1987) pivot: Phi^{-1}(F_{t_nu}(t))."""
    if math.isnan(t) or math.isnan(nu):
        return math.nan
    if t == 0.0:
        return 0.0
    if t > 0.0:
        return _norm_inv_from_log_tail(log_student_t_sf(t, nu))
    return -_norm_inv_from_log_tail(log_student_t_sf(-t, nu))


def _student_t_log_pdf(t: float, nu: float) -> float:
    return (
        lgamma(0.5 * (nu + 1.0))
        - lgamma(0.5 * nu)
        - 0.5 * math.log(nu * math.pi)
        - 0.5 * (nu + 1.0) * log1p((t * t) / nu)
    )


def _cornish_fisher_t_init(q_upper: float, nu: float) -> float:
    """Hill (1970) Cornish-Fisher initial guess for upper tail q_upper in (0, 0.5]."""
    z = -_norm_inv_lower_tail(q_upper)
    z2 = z * z
    g1 = 0.25 * (z2 + 1.0) * z
    g2 = ((5.0 * z2 + 16.0) * z2 + 3.0) * z / 96.0
    g3 = (((3.0 * z2 + 19.0) * z2 + 17.0) * z2 - 15.0) * z / 384.0
    g4 = ((((79.0 * z2 + 776.0) * z2 + 1482.0) * z2 - 1920.0) * z2 - 945.0) * z / 92160.0
    inv_nu = 1.0 / nu
    return z + inv_nu * (g1 + inv_nu * (g2 + inv_nu * (g3 + inv_nu * g4)))


def student_t_quantile(p: float, nu: float) -> float:
    """Student-t quantile via Hill (1970) Cornish-Fisher + safeguarded Newton iteration."""
    if math.isnan(p) or math.isnan(nu) or nu <= 0.0:
        return math.nan
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    if p == 0.5:
        return 0.0

    negate = p < 0.5
    q = p if negate else 1.0 - p
    log_q = math.log(q)

    # Initial guess
    if nu >= 2.0:
        t = _cornish_fisher_t_init(q, nu)
        if not math.isfinite(t) or t < 0.0:
            t = max(0.0, -_norm_inv_lower_tail(q))
    else:
        t = max(0.0, -_norm_inv_lower_tail(q))

    # Safeguarded Newton iteration on g(t) = log_student_t_sf(t, nu) - log_q = 0
    # g'(t) = -f_t(t) / S_t(t) = -exp(log_pdf - log_sf)
    lo = 0.0
    hi = max(t * 2.0, 2.0)
    while log_student_t_sf(hi, nu) > log_q:
        hi *= 2.0
    t = min(max(t, lo), hi)

    for _ in range(30):
        log_sf = log_student_t_sf(t, nu)
        diff = log_sf - log_q
        if abs(diff) <= 1e-13:
            break
        if diff > 0.0:
            lo = t
        else:
            hi = t
        log_pdf = _student_t_log_pdf(t, nu)
        # Step = diff / exp(log_pdf - log_sf) = diff * exp(log_sf - log_pdf)
        log_ratio = log_sf - log_pdf
        if log_ratio < 50.0:
            step = diff * math.exp(log_ratio)
            cand = t + step
        else:
            cand = 0.5 * (lo + hi)
        if not (lo < cand < hi):
            cand = 0.5 * (lo + hi)
        if abs(cand - t) <= 1e-13 * max(1.0, abs(cand)):
            t = cand
            break
        t = cand

    return -t if negate else t


def logsumexp(values: Sequence[float]) -> float:
    """Numerically stable log-sum-exp."""
    if not values:
        return -math.inf
    m = max(values)
    if math.isinf(m):
        return m
    total = 0.0
    for v in values:
        total += math.exp(v - m)
    return m + math.log(total)


def round_half_even(value: float) -> int:
    """Exact IEEE-754 HALF_EVEN rounding matching Dart `PyMath.roundHalfEven`."""
    if not math.isfinite(value):
        raise ValueError(f"round_half_even requires finite value, got {value}")
    return int(round(value))


def round_to(value: float, digits: int) -> float:
    """Exact Python HALF_EVEN rounding matching Dart `PyMath.roundTo`."""
    if not math.isfinite(value):
        raise ValueError(f"round_to requires finite value, got {value}")
    if value == 0.0:
        return 0.0
    res = float(round(value, digits))
    return 0.0 if res == 0.0 else res


def hermite_smoothstep(n_eff: float, low: float = 2.0, high: float = 7.0) -> float:
    """C^1 cubic Hermite smoothstep gating g(n_eff) = 3u^2 - 2u^3 (Conflict #5)."""
    if high <= low:
        return 1.0 if n_eff >= high else 0.0
    u = (n_eff - low) / (high - low)
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * (3.0 - 2.0 * u)
