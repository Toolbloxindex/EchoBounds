"""Bounds for a nonnegative direct signal and an overlapping delayed echo.

The solver only suggests contrast directions. Integer inequalities certify their signs.
"""

from fractions import Fraction
from functools import lru_cache
import math
import numpy as np
from scipy.optimize import nnls


def ratio(v):
    if isinstance(v, float):
        raise TypeError("Pass exact decimals or fractions")
    r = Fraction(v)
    if r <= 0 or r > 1:
        raise ValueError("use delayed / direct in (0,1]")
    return r


def lags(clip_ms, dt_ms):
    """Integer destinations which a continuous delay can touch in integrated bins."""
    low, high = map(Fraction, clip_ms)
    tick = Fraction(dt_ms)
    if tick <= 0 or low < tick or high < low:
        raise ValueError("incompatible delay")
    return tuple(range(math.floor(low / tick), math.ceil(high / tick) + 1))


def schedule(n, delays, ranges):
    delays = tuple(sorted(set(map(int, delays))))
    rr = sorted({ratio(v) for v in ranges})
    if not delays or not rr or delays[0] <= 0 or delays[-1] >= n:
        raise ValueError("check delay grid")
    return delays, (rr[0], rr[-1]) if len(rr) > 1 else (rr[0],)


def signs(vector, delays, ranges):
    """Pure integer audit including direct arrivals outside the observed crop."""
    z = tuple(vector)
    if not all(type(v) is int for v in z) or not z or not any(z):
        raise ValueError("no integer witness")
    ds, rs = schedule(len(z), delays, ranges)
    # A missing bin simply contributes zero to the observed contrast.
    worst = -math.inf
    for d in ds:
        for i in range(-d, len(z)):
            a = z[i] if i >= 0 else 0
            b = z[i + d] if i + d < len(z) else 0
            for r in rs:
                worst = max(worst, r.denominator * a + r.numerator * b)
    return int(worst)


@lru_cache(maxsize=256)
def columns(n, delays, ratios):
    """All allowed non-negative contributions. Independent edge bins allow carry-in/out."""
    ds, rs = schedule(n, delays, ratios)
    pairs = []
    for d in ds:
        for r in rs:
            a = np.arange(n - d)
            g = np.zeros((n, len(a)))
            g[a, a] = 1
            g[a + d, a] = float(r)
            pairs.append(g)
    border = sorted(set(range(max(ds))) | set(range(n - max(ds), n)))
    g = np.zeros((n, len(border)))
    g[border, range(len(border))] = 1
    result = np.column_stack([*pairs, g])
    result.setflags(write=False)
    return result


def distance(record, delays, ranges):
    b = np.asarray(record, dtype=np.float64)
    if b.ndim != 1 or not np.isfinite(b).all():
        raise ValueError("need finite vector")
    ds, rs = schedule(len(b), delays, ranges)
    g = columns(len(b), ds, rs)
    p, d = nnls(g, b, maxiter=8 * g.shape[1])
    fit = g @ p
    residual = b - fit
    kkt = float((g.T @ residual).max())
    if kkt > 1e-6 * max(1, np.linalg.norm(b)) or np.min(p) < -1e-12:
        raise ArithmeticError("projection did not converge")
    return float(d), fit, residual


def witness(draft, delays, ranges, scale=10**9):
    """Round downward, then shift all coordinates downward only if required."""
    z = np.asarray(draft, float)
    if not np.isfinite(z).all() or z.ndim != 1:
        raise ValueError("bad contrast")
    h = float(np.linalg.norm(z))
    if h < 1e-8:
        return None
    t = [math.floor(float(v) * scale / h) for v in z]
    a = signs(t, delays, ranges)
    if a > 0:
        t = [v - a for v in t]
    if not any(t):
        return None
    if signs(t, delays, ranges) > 0:
        raise ValueError("invalid integer residual")
    return t


def fit_weight(learn, delays, ranges):
    d, _, res = distance(learn, delays, ranges)
    return d, witness(res, delays, ranges)


def standardize(coef):
    x = np.array(coef, float)
    return x / np.linalg.norm(x)


def rectangular(n, start, end, delays, ratio_exact):
    """A closed-form check on one interval. Times outside the crop are unconstrained."""
    r = ratio(ratio_exact)
    ds, rs = schedule(n, delays, [r])
    if not 0 <= start < end <= n or start < max(ds) or end + max(ds) > n:
        raise ValueError("unobserved neighbor")
    p, q = r.numerator, r.denominator
    t = [0] * n
    before = set()
    after = set()
    for i in range(start, end):
        t[i] += p * q
        for d in ds:
            before.add(i - d)
            after.add(i + d)
    for j in before:
        t[j] -= p * p
    for j in after:
        t[j] -= q * q
    if signs(t, ds, rs) > 0:
        raise ValueError("inequality violated")
    return t


def missing_level(y, d, r):
    """A free unknown baseline can explain every finite relative record. Exhibit one."""
    r = float(ratio(r))
    y = np.asarray(y, dtype=float)
    if not 1 <= d < len(y):
        raise ValueError("unknown lag")
    z = y.copy()
    for i in range(d, len(z)):
        z[i] -= r * z[i - d]
    pad = max(0.0, -float(z.min()))
    direct = np.r_[np.full(d, pad), z + pad]
    return (1 + r) * pad, direct


def paired_bounds(x, y):
    """Noise-free adjacent-bin split. Equal-length leading samples and one extra late bin."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (
        x.ndim != 1
        or y.shape != (len(x) + 1,)
        or x.min() < 0
        or y.min() < 0
        or x.sum() <= 0
        or y.sum() <= 0
    ):
        raise ValueError("positive profiles needed")
    a = x / x.sum()
    b = y / y.sum()
    # Each source bin deposits in its own or the next late bin. Check both cumulative envelopes.
    lo = np.r_[0, np.cumsum(a)[:-1]]
    hi = np.cumsum(a)
    c = np.cumsum(b)[:-1]
    return float(max(np.max(c - hi), np.max(lo - c), 0))
