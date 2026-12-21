"""A direct Fourier test with the lower-zone response removed analytically."""

import numpy as np

K = np.arange(25, 44)
F = K / 48.0
LOW = F - 1
TICK = 0.00098304


def regress(obs, phase, f, row, spread, seed):
    """Fit the first upper alias after canceling the low-frequency component.

    Within each 12.5 MHz interval, allow arbitrary complex brightness and slope
    of the low-frequency waveform at every Fourier ordinate. Downweight channels
    near zeros of the low-frequency response using the original design matrix.
    """
    y = np.fft.fft(obs, axis=1)[:, K - 48]
    v = y * np.exp(-2j * np.pi * (phase[:, None] - 24) * LOW)
    rng = np.random.default_rng(seed)
    sums = {m: np.zeros(len(K), complex) for m in ["first", "random", "reversed"]}
    den = {m: np.zeros(len(K)) for m in sums}
    zones = (row // 512).astype(int)
    for i in np.unique(zones):
        use = zones == i
        if use.sum() < 16:
            continue
        g = f[use]
        delta = phase[use]
        # Orthogonal lower-band nuisance space across native channels.
        h0 = np.sinc(spread[use, None] * LOW) * np.sinc(LOW)
        a = h0 / np.sqrt((h0**2).sum(0).clip(1.0e-14))
        b = h0 * (g - g.mean())[:, None]
        b -= a * (a * b).sum(0)
        b /= np.sqrt((b**2).sum(0).clip(1.0e-14))
        hv = np.sinc(spread[use, None] * F) * np.sinc(F)
        for tag, d in (
            ("first", delta),
            ("random", rng.permutation(delta)),
            ("reversed", -delta),
        ):
            q = hv * np.exp(2j * np.pi * d[:, None])
            w = q - a * (a * q).sum(0) - b * (b * q).sum(0)
            sums[tag] += (w.conj() * v[use]).sum(0)
            den[tag] += (abs(w) ** 2).sum(0)
    return {m: sums[m] / np.sqrt(den[m].clip(1.0e-10)) for m in sums}, den


def alias_design(z, channels):
    f = z["f"][channels]
    phase = z["delay"] / z["step"]
    frac = phase - 0.5 * (phase.max() + phase.min())
    mu = z["noise"][0, channels, None]
    sd = z["noise"][1, channels, None]
    obs = (z["y"][channels] - mu) / sd
    fit = z["fit"][channels] / sd
    width = (
        2.0
        * float(z["dmc"])
        * float(z["dm"])
        * (400.0 / 16384)
        / (f**3 * float(z["step"]))
    )
    d = frac[channels]
    rows = z["row"][channels]
    a, h = regress(obs, d, f, rows, width, 12530)
    b, _ = regress(obs - fit, d, f, rows, width, 12530)
    return dict(
        **a, deviation=b["first"], control=b["random"], strength=np.sqrt(h["first"])
    )


def corr(u, v):
    return float(
        (np.vdot(u, v)).real / max(1e-14, np.linalg.norm(u) * np.linalg.norm(v))
    )


def alias_score(coef, y, ok, direct):
    assert y.shape == (32 * 48,) and len(direct) == 48 * 16
    time = (np.arange(len(y)) + 0.5) / 32 - 24.5
    basis = np.exp(-2j * np.pi * time[:, None] * F)
    # Average masks in the direct prediction and in the registered observation.
    ref = np.where(ok, y, 0.0)
    g = ref @ basis
    p = (
        np.interp(
            time, (np.arange(len(direct)) + 0.5) / 16 - 24.5, direct, left=0, right=0
        )
        * ok
    )
    m = p @ basis
    scale = max(0.0, ref @ p) / max(1.0e-14, p @ p)
    r = g - scale * m
    w = coef["strength"]
    return dict(
        correct=corr(coef["first"], g),
        shuffled=corr(coef["random"], g),
        reversed=corr(coef["reversed"], g),
        delayed=corr(coef["first"] * np.exp(-2j * np.pi * F * 8), g),
        excess=corr(coef["deviation"], r),
        control=corr(coef["control"], r),
        direction=corr(coef["first"], m),
        linear=float(
            np.real(np.vdot(coef["first"], g)) / max(1.0e-14, np.linalg.norm(g))
        ),
        model_power=float(np.linalg.norm(m * scale)),
        power=float(np.linalg.norm(g)),
        min_information=float(w.min()),
        max_information=float(w.max()),
    )


def synthetic():
    # A true upper alias and a much larger, frequency-dependent lower alias
    # yield identical sampled time harmonics but have different phase slopes.
    rng = np.random.default_rng(34971)
    n = 448
    d = rng.uniform(-0.5, 0.5, n)
    f = np.linspace(440.0, 450.0, n)
    width = rng.uniform(0.25, 0.55, n)
    t = np.arange(48) - 24 + d[:, None]
    truth = rng.normal(size=len(F)) + 1j * rng.normal(size=len(F))
    nuisance = (
        (1 + (f - f.mean()) * 0.05)[:, None]
        * (rng.normal(size=len(F)) + 1j * rng.normal(size=len(F)))
        * 500.0
    )

    def synth(a, c):
        transfer = np.sinc(c) * np.sinc(width[:, None] * c)
        y = np.exp(2j * np.pi * t[:, :, None] * c)
        return (y * (transfer * a)[:, None, :]).sum(2).real / 24.0

    low = synth(nuisance, LOW)
    high = synth(truth, F)
    v, h = regress(high + low, d, f, np.arange(n), width, 10001)
    x, _ = regress(low, d, f, np.arange(n), width, 10001)
    scale = np.sqrt(h["first"])
    diff = float(abs(v["first"] / scale - truth).max())
    leak = float(abs(x["first"] / scale).max())
    assert diff < 1.0e-8 and leak < 1.0e-8
    print("induced 500-times lower alias, errors", diff, leak)


if __name__ == "__main__":
    synthetic()
