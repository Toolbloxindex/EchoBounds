"""Adversarial checks on pulse shapes, a physically sampled impulse and integration."""

import numpy as np
from scipy.special import ndtr
from scipy.integrate import quad
from scipy.optimize import brentq
import exposure as ex


def exact_integral():
    # Compare phase-weighted integrated areas to direct integration over y.
    rng = np.random.default_rng(8822)
    n = 256
    tau = 10 ** rng.uniform(-1.6, 2.0, n)
    w = 10 ** rng.uniform(-3.0, 0.9, n)
    ratio = 10 ** rng.uniform(0.001, 1.9, n)
    ytop = ratio**0.25 - ratio**-0.25
    tick = ex.TICK
    values = ex.weighted(
        ex.invert(w / tau),
        0.5 * np.log(ratio),
        ex.invert(tick / tau),
        ex.invert(2 * tick / tau),
        tau / tick,
    )
    errs = []
    for a, b, y, v in zip(tau, w, ytop, values, strict=True):

        def lag(t):
            r = np.hypot(t, 2)
            return a * (t * r / 2 + np.log((r + t) / (r - t)))

        def integrand(x):
            d = lag(x)
            if d < b:
                return 0
            return 2 * x * max(0.0, min(1.0, d / tick - 1))

        cuts = [
            brentq(lambda x: lag(x) - s, 0, y, xtol=1e-14)
            for s in (b, tick, 2 * tick)
            if s < lag(y)
        ]
        area, error = quad(integrand, 0, y, points=cuts, epsabs=1e-11, epsrel=1e-11)
        errs.append(abs(v - area))
    print("Direct y integral", n, "max error", max(errs))
    assert max(errs) < 1e-10
    # Every sigma threshold is found by two separate equations.
    inv, _, _ = ex.shape_inverse()
    crit = []
    for rr in ratio:
        x = brentq(lambda x: (x * x - 1 / x**2) / 2 - 2 * np.log(x) - np.log(rr), 1, 10)
        miss = inv(ex.B(0.5 * np.log(rr)) / (x + 1 / x)) - 0.5 * np.log(rr)
        crit.append(abs(miss))
    assert max(crit) < 1e-10
    print("Gaussian second-order contact", n, "max error", max(crit))


def impulse():
    n = 1024
    phase = (np.arange(n) + 0.5) / n
    count = 0
    for j in range(129):
        d = j / 32
        a = np.zeros((n, 7))
        i = np.arange(n)
        a[i, 1] = 1.0
        a[i, 1 + np.floor(phase + d).astype(int)] += 0.4
        peaks = ((a[:, 1:-1] > a[:, 2:]) & (a[:, 1:-1] > a[:, :-2])).sum(1)
        assert np.mean(peaks == 2) == np.clip(d - 1, 0, 1)
        count += len(i)
    print("Positive impulse pairs at every phase", count)


def multi():
    # A two-peaked source violates the hypothesis and can give two peaks even
    # below a tick. The second maximum is intrinsic.
    t = np.arange(20)

    def p(t):
        return np.exp(-2 * (t - 5) ** 2) + 0.9 * np.exp(-2 * (t - 10) ** 2)

    y = p(t) + 0.5 * p(t - 0.3)
    assert np.count_nonzero((y[1:-1] > y[2:]) & (y[1:-1] > y[:-2])) == 2


def gauss():
    # Physically integrated bins, no fractional linear shift of noisy data.
    rng = np.random.default_rng(66784)
    t = np.arange(-15.0, 34.0)
    n = 512
    phi = (np.arange(n) + 0.5) / n
    ctr = t[None, :] - phi[:, None]
    cnt = hits = 0
    for _ in range(256):
        s = 10 ** rng.uniform(-1.3, 0.55)
        d = rng.uniform(0.06, 10.0)
        r = 10 ** rng.uniform(0.002, 1.20)

        def obs(x):
            z = np.abs(x)
            return ndtr((0.5 - z) / s) - ndtr((-0.5 - z) / s)

        v = obs(ctr) + obs(ctr - d) / r
        left = v[:, 1:-1] - v[:, :-2]
        right = v[:, 1:-1] - v[:, 2:]
        maxima = (left > 1e-11) & (right > 1e-11)
        ok = maxima.sum(1) >= 2
        # A robust strict peak must have a downstep and later upstep.
        assert ok.sum() <= np.ceil(n * np.clip(d - 1, 0, 1))
        split = brentq(lambda q: np.sinh(2 * q) - 2 * q - np.log(r), 0.0, 3.0)
        if d <= 2 * s * np.cosh(split):
            assert ok.sum() == 0
        hits += ok.sum()
        cnt += len(ok)
    print("Integrated Gaussian pulse pairs", cnt, "pairs with two clear maxima", hits)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("use assertions")
    exact_integral()
    impulse()
    multi()
    gauss()
    print("PASS phase and Gaussian bounds and an intrinsic multi-peak counterexample")
