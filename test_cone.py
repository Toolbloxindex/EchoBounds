"""Direct time integration, exact signs, missing baseline controls and independent LP."""

from fractions import Fraction as F
import unittest
import numpy as np
from scipy.optimize import linprog
from cone import (
    columns,
    distance,
    fit_weight,
    lags,
    missing_level,
    paired_bounds,
    rectangular,
    signs,
)


def physical_profile(x, lag, r, n, ticks=20):
    """Average a much more finely sampled waveform. Never call the matrix builder."""
    sig = np.zeros_like(x)
    sig[lag:] = float(r) * x[:-lag]
    packed = (x + sig).reshape(-1, ticks).sum(-1)
    return packed[-n:]


class TestEcho(unittest.TestCase):
    def test_fractional(self):
        for lag in ["8.82", "6.86"]:
            self.assertEqual(
                lags((lag, lag), "0.98304"), (8, 9) if lag == "8.82" else (6, 7)
            )
        self.assertEqual(lags(("7", "7"), "1"), (7,))
        self.assertEqual(lags(("7", "8.1"), "1"), (7, 8, 9))
        r = F(100, 257)
        rng = np.random.default_rng(9541)
        n = 34
        for offset in range(20):
            actual = 8 * 20 + offset
            d = lags((str(actual), str(actual)), "20")
            for _ in range(4):
                x = rng.random(20 * (n + 12)) ** 10
                y = physical_profile(x, actual, r, n)
                err, _, _ = distance(y, d, [r])
                self.assertLess(err, 1e-8)
                for k in (0, 1, 7):
                    c = rng.normal(size=n)
                    _, w = fit_weight(c, d, [r])
                    if w is not None:
                        self.assertLessEqual(signs(w, d, [r]), 0)
                        self.assertLessEqual(float(np.dot(w, y)), 1e-4)
        print("80 profiles with exact and fractional delays")

    def test_projection_against_linear_program(self):
        rng = np.random.default_rng(5302)
        n = 30
        for ds, ranges in [((5, 6), [F(1, 2)]), ((7, 8, 9), [F(2, 7), F(4, 5)])]:
            A = columns(n, ds, tuple(ranges))
            for j in range(28):
                y = rng.exponential(1, size=n)
                if j % 2 == 0:
                    y = A @ rng.exponential(1, size=A.shape[1])
                lp = linprog(
                    np.zeros(A.shape[1]),
                    A_eq=A,
                    b_eq=y,
                    bounds=(0, None),
                    method="highs",
                    options={"presolve": True},
                )
                d, w = fit_weight(y, ds, ranges)
                self.assertEqual(lp.success, d < 1e-7)
                if not lp.success:
                    self.assertIsNotNone(w)
                    self.assertLessEqual(signs(w, ds, ranges), 0)
                    self.assertGreater(float(np.dot(w, y)), 0)
                    m = np.asarray(w, dtype=float)
                    self.assertLessEqual(
                        abs(float(m @ y / np.linalg.norm(m)) - d), 1e-5
                    )
        print("56 independent LP comparisons")

    def test_interval(self):
        for k in range(1, 10):
            for r in (F(1, 8), F(1, 2), F(3, 5), F(1)):
                for dx in [1, 3, 7, 10]:
                    t = rectangular(33, 11, 11 + dx, [k, k + 1], r)
                    self.assertLessEqual(signs(t, [k, k + 1], [r]), 0)
        # A late bright bin may have its echo beyond the finite record.
        e = np.zeros(34)
        e[-1] = 1
        self.assertLess(distance(e, [7, 8], [F(1, 2)])[0], 1e-12)
        e = e[::-1]
        self.assertLess(distance(e, [7, 8], [F(1, 2)])[0], 1e-12)
        # A positive spike with missing predecessors and successors in the crop cannot.
        e = np.zeros(34)
        e[16] = 1
        d, w = fit_weight(e, [7, 8], [F(1, 2)])
        self.assertGreater(d, 0.1)
        self.assertGreater(w[16], 0)
        z = w[:]
        z[-1] = 1
        self.assertGreater(signs(z, [7, 8], [F(1, 2)]), 0)

    def test_unrestricted_level(self):
        rng = np.random.default_rng(4)
        for r in [F(1, 9), F(100, 177), F(1)]:
            for d in [1, 5, 9]:
                x = rng.normal(size=210)
                level, direct = missing_level(x, d, r)
                self.assertGreaterEqual(direct.min(), 0)
                np.testing.assert_allclose(
                    direct[d:] + float(r) * direct[:-d], x + level, rtol=0, atol=2e-13
                )
        print("Unknown additive level can erase every constraint")

    def test_separated(self):
        rng = np.random.default_rng(2029)
        for n in range(2, 30):
            a = rng.random(n)
            b = rng.random(n)
            x = a + b
            y = np.r_[a, 0] + np.r_[0, b]
            self.assertLess(paired_bounds(x, 3 * y), 1e-12)
            self.assertGreater(paired_bounds(x, [1] + [0] * n), 0)


if __name__ == "__main__":
    unittest.main()
