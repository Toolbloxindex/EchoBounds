"""Shape and phase regression tests independent of all FRB data.

Only Python 3.10+ and NumPy. Use delays and widths in units of one tick.
The point-sampled Gaussian probability uses a three-root formula.
The integrated Gaussian column is a direct uniform midpoint grid, not a proof.
"""
import os
for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
from math import erf, expm1, log, sqrt
import numpy as np


def cap(d):
    return min(1., max(0., d-1))


def root(f, left, right):
    """Monotone bisection with f(left)<0<f(right), possibly singular endpoints."""
    for _ in range(90):
        x = (left+right)/2
        if x == left or x == right:
            break
        if f(x) > 0:
            right = x
        else:
            left = x
    return (left+right)/2


def gaussian_point(d, sigma, ratio):
    """Exact phase formula up to numerical root isolation. Earlier image stronger."""
    assert d >= 0 and sigma > 0 and ratio >= 1
    if d <= 1:
        return 0.
    var = sigma*sigma

    def log_h(x):
        return -(x-.5)**2/(2*var) + log(-expm1(-x/var))

    def phi(x):
        return log_h(x) - log_h(d-x) + log(ratio)

    def reciprocal(x):
        return 0. if x > 680 else 1/expm1(x)

    def slope_scaled(x):
        return 1-d + reciprocal(x/var) + reciprocal((d-x)/var)

    if slope_scaled(d/2) >= 0:
        return 0.
    a = root(lambda x: -slope_scaled(x), 0., d/2)
    if phi(d-a) >= 0:
        return 0.
    r1 = root(phi, 0., a)
    r2 = root(lambda x: -phi(x), a, d-a)
    r3 = root(phi, d-a, d)
    return max(0., min(1., r2-r1) + min(1., r3-r2)-1.)


def direct(d, profile, ratio, n=16384):
    phase = (np.arange(n) + .5)/n
    t = np.arange(-3, int(d)+5)[None, :] + phase[:, None]
    y = profile(t) + profile(t-d)/ratio
    peaks = (y[:, 1:-1] > y[:, :-2]) & (y[:, 1:-1] > y[:, 2:])
    return np.mean(np.sum(peaks, axis=1) >= 2)


def main():
    if not __debug__:
        raise SystemExit("Assertions required")
    n = 16384
    # A compact triangular pulse attains the envelope for every lag.
    for d in (0., .3, .99999, 1., 1.15, 1.375, 1.7, 1.98, 2., 2.4, 5.2):
        for ratio in (1., 2., 30.):
            p = direct(d, lambda x: np.maximum(0., 1-2*np.abs(x)), ratio, n)
            assert abs(p-cap(d)) < 2/n
    print("Triangle sharpness, 33 phase checks passed.")
    print("d/T sigma/T ratio cap Gaussian_point point_grid boxcar_grid")
    for d, w, r in [(1.2,.1,2), (1.5,.1,2), (1.5,.4,2), (1.5,.4,5),
                    (1.8,.4,2), (1.8,.6,2), (2.,.5,2), (2.,.6,4),
                    (2.5,.8,2), (3.,1.,2), (3.,1.,5), (4.,1.,5)]:
        def point(x):
            return np.exp(-.5*(x/w)**2)
        def integrated(x):
            s = sqrt(2)*w
            return np.fromiter((erf((p+.5)/s)-erf((p-.5)/s) for p in x.flat),
                               dtype=float, count=x.size).reshape(x.shape)
        pred = gaussian_point(d, w, r)
        sample = direct(d, point, r, n)
        bins = direct(d, integrated, r, n)
        assert abs(sample-pred) < 3/n
        assert pred <= cap(d)+1e-12 and bins <= cap(d)+2/n
        print(*(f"{v:.6f}" for v in (d,w,r,cap(d),pred,sample,bins)))
    # An intrinsically split signal can have two peaks even at zero delay.
    def split(t):
        return np.maximum(0, 1-2*np.abs(t)) + np.maximum(0, 1-2*np.abs(t-3))
    assert direct(0., split, 3) == 1.
    print("Negative control: intrinsic doublet yields two peaks at zero lag.")


if __name__ == "__main__":
    main()
