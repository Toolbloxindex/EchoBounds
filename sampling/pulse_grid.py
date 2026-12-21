"""Portable pulse comparator. NumPy only. No high-rate powers or labels.

Input is a dict of the original coarse y, f, delay, dm, dmc, step and noise.
centers is the list of high-rate channel center frequencies in MHz.
predict() returns (shapes, selected). Every output shape has 768 real samples
with time given by the fitted offset from the same coarse grid. This version
retains the selected shift. The independent study profiled it out.
"""

import numpy as np


def predict(data, centers):
    q, n, tick = 16, 768, 0.00098304
    sigmas = np.geomspace(0.05, 4, 18)
    decays = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
    assert abs(float(data["step"]) / tick - 1) < 1e-4
    f = np.asarray(data["f"], dtype=float)
    g = np.sort(np.asarray(centers, dtype=float))
    j = np.searchsorted(g, f)
    d = np.minimum(
        abs(f - g[np.maximum(j - 1, 0)]), abs(f - g[np.minimum(j, len(g) - 1)])
    )
    use = d <= 400 / 2048 + 1e-8
    raw = data["y"][use]
    mean, std = np.asarray(data["noise"], dtype=float)[:, use]
    z = (raw - mean[:, None]) / std[:, None]
    assert z.shape[1] == 48 and np.all(np.isfinite(z)) and np.min(std) > 0
    f = f[use]
    anchor = (np.min(data["delay"]) + np.max(data["delay"])) / 2
    delay = data["delay"][use]
    phase = np.maximum(
        0,
        np.minimum(
            q - 1,
            np.floor(q * ((delay - anchor) / float(data["step"]) + 0.5)).astype(int),
        ),
    )
    span = 2 * float(data["dmc"]) * float(data["dm"]) * (400 / 16384) / (tick * f**3)
    assert np.min(phase) >= 0 and (delay.max() - delay.min()) / tick < 1.001
    # Build intrinsic pulses once per call, before instrumental integration.
    t = np.arange(n) / q
    a = np.minimum(t, n / q - t)
    pulses = []
    for sig in sigmas:
        bell = np.exp(-0.5 * (a / sig) ** 2)
        for tau in decays:
            v = (
                bell
                if not tau
                else np.fft.irfft(
                    np.fft.rfft(bell) * np.fft.rfft(np.exp(-t / tau)), n=n
                )
            )
            pulses.append(v / v.max())
    bank = np.asarray(pulses)
    source = np.fft.rfft(bank, axis=1)
    h = np.fft.rfftfreq(n) * q
    out, selected = {}, {}
    for fold in (False, True):
        # Linear correlation and energy sums permit an independent gain and
        # circular shift at every candidate width and exponential decay.
        dot = np.zeros_like(source)
        sq = np.zeros_like(source)
        for group in np.array_split(np.argsort(span), 4):
            w = np.bincount(phase[group], minlength=q) / len(f)
            obs = np.zeros((q, 48))
            np.add.at(obs, phase[group], z[group] / len(f))
            model = source * (np.sinc(h) * np.sinc(h * np.median(span[group])))
            if fold:
                # The phase distribution remains available, its association
                # with individual amplitudes is removed.
                model *= np.fft.rfft(w / w.sum(), n=n).conj()
                obs[0] = obs.sum(axis=0)
                obs[1:] = 0
                w[0] = w.sum()
                w[1:] = 0
            dot += model.conj() * np.fft.rfft(obs.T.reshape(n))
            sq += np.fft.rfft(
                np.fft.irfft(model, n=n, axis=1) ** 2, axis=1
            ).conj() * np.fft.rfft(np.tile(w, 48))
        energy = np.fft.irfft(sq, n=n, axis=1)
        assert np.min(energy) > 0
        objective = np.maximum(0, np.fft.irfft(dot, n=n, axis=1)) ** 2 / energy
        for tail in (False, True):
            rows = (
                np.arange(len(bank)) if tail else np.arange(0, len(bank), len(decays))
            )
            index = rows[np.argmax(np.max(objective[rows], axis=1))]
            name = ("tail_" if tail else "gauss_") + ("fold" if fold else "phase")
            out[name] = np.roll(
                np.maximum(0, bank[index]), int(np.argmax(objective[index]))
            )
            selected[name] = dict(
                sigma_ticks=float(sigmas[index // len(decays)]),
                decay_ticks=decays[index % len(decays)],
                fit_shift=int(np.argmax(objective[index])),
            )
    return out, selected
