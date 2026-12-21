"""Independent, synthetic controls for array alignment and the pulse metric."""

import unittest
import numpy as np
from study import (
    FINE,
    stack,
    evaluate,
    upsample,
    start_shifts,
    peak,
    compare,
    totals,
    BLIND,
    AWARE,
)
from predict import KEYS, prominence


class TestAlignment(unittest.TestCase):
    def test_reverse_delay_and_no_wrapping(self):
        rng = np.random.default_rng(591234)
        n = 4096
        m = 65
        t = np.arange(n)
        f = np.linspace(411.0, 785.0, m)
        dm = 97.3
        dt = FINE / 1e3
        delay = (1 / f**2 - 1 / f.max() ** 2) * dm / 0.000241
        d = np.arange(m) - 32
        a = (
            19
            + rng.normal(0.0, 1.0, size=(m, n))
            + 3 * np.exp(-0.5 * ((t[None, :] + d[:, None] - 1277) / 7) ** 2)
        )
        a[d < 0, 0] = 1e6
        a[d > 0, -1] = 1e6
        z = dict(t=delay + d * dt + 0.045, dm=dm, dt=dt, f=f, power=a)
        assert np.all(start_shifts(z, dm) == d)
        y, ok, log = stack(z, dm)
        snr, j, width = peak(y, ok)
        self.assertLess(abs(j - 1277), 4)
        self.assertGreater(snr, 60)
        self.assertLess(max(y), 40)
        self.assertEqual(log["channels"], m)
        self.assertEqual(log["max_shift"], 32)

    def test_unequal_gain(self):
        rng = np.random.default_rng(8192)
        for w in (1, 3, 7, 23, 61):
            t = np.arange(768)
            pred = np.exp(-0.5 * ((t - 384.0) / w) ** 2)
            signal = np.roll(upsample(pred) * 37, 89)
            ok = np.ones_like(signal, bool)
            result = evaluate(signal, ok, dict(same=pred, empty=0.0 * pred), 0.10)
            self.assertAlmostEqual(result["results"]["same"]["loss"], 0.0, 12)
            self.assertAlmostEqual(result["results"]["empty"]["loss"], 1.0, 12)
            mask = rng.random(signal.size) > 0.05
            ref = signal[0:1024].copy()
            mask = mask[:1024]
            win = compare(ref, mask, np.zeros(1536), 505, 0.10)
            self.assertEqual(win["loss"], 1.0)

    def test_incomplete(self):
        y = np.zeros(2000)
        y[10] = 50.0
        r = evaluate(y, np.ones(2000, bool), {}, 0.1)
        self.assertFalse(r["results"])
        self.assertLess(r["detection"]["fraction"], 0.75)

    def test_prominence(self):
        x = np.zeros(768)
        x[301] = 1
        self.assertEqual(prominence(x), 0)
        x[324] = 0.7
        self.assertAlmostEqual(prominence(x), 0.7, 12)

    def test_paired_aggregation(self):
        items = {}
        for i in range(8):
            row = dict.fromkeys(KEYS, 0.8)
            row["timed"] = 0.2
            row[BLIND[0]] = 0.1 if i % 2 else 0.6
            row[BLIND[1]] = 0.6 if i % 2 else 0.1
            row[AWARE[-1]] = 0.3
            items[str(i)] = {"results": {m: {"loss": l} for m, l in row.items()}}
        t = totals(items)
        self.assertEqual(t["n"], 8)
        self.assertAlmostEqual(t["blind"]["gain"], 1 - 2 / 3.5)
        self.assertAlmostEqual(t["aware"]["gain"], 1 - 2 / 3)
        self.assertEqual(t["blind"]["wins"], 4)


if __name__ == "__main__":
    unittest.main()
