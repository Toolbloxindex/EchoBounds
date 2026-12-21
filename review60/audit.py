"""Independent time-domain and Fourier replication, without project imports."""

import sys
import json
from pathlib import Path
import numpy as np
from inventory import TAGS, TICK, verify_ledger

C = slice(272, 1296)  # 1024 centers between -16 and +16 ticks
R = np.arange(25, 44)
F = R / 48
U = F - 1
PH = 2j * np.pi
EX = np.exp(-PH * np.outer(np.arange(48) - 24, U))
SPECTRUM = np.exp(-PH / 1024 * np.outer(np.arange(1, 65), np.arange(1024)))
EXTRA = 32
LAGS = np.arange(-12, 13) / 16


def cosine(x, y):
    norm = np.linalg.norm(x, axis=-1) * np.linalg.norm(y)
    return (x.conj() * y).sum(axis=-1).real / np.maximum(1e-14, norm)


def regress(y, model, s, delta, width, zone, alternate=False):
    """Residualize by QR in each frequency interval. Direct negative-frequency DFT."""
    rng = np.random.default_rng(12530)
    rand = np.random.default_rng(8437)
    lower = np.exp(-PH * np.outer(delta, U))
    low = np.sinc(U) * np.sinc(np.outer(width, U))
    high = np.sinc(F) * np.sinc(np.outer(width, F))
    raw = lower * (y @ EX)
    dev = lower * ((y - model) @ EX)
    n = 2 if alternate else 3 + EXTRA
    powers = np.zeros((n, len(F)))
    dots = np.zeros((n, len(F)), complex)
    sub = np.zeros((min(n, 2), len(F)), complex)
    for k in np.unique(zone):
        idx = np.flatnonzero(zone == k)
        if len(idx) < 16:
            continue
        x = (s[idx] - s[idx].mean()) / np.ptp(s[idx])
        design = np.vander(x, 3 if alternate else 2, increasing=True)
        Q = np.linalg.qr(low[idx].T[:, :, None] * design[None])[0]
        d = delta[idx]
        phase = [d, rng.permutation(d)]
        if not alternate:
            phase += [-d] + [rand.permutation(d) for _ in range(EXTRA)]
        H = high[idx].T[:, :, None] * np.exp(PH * np.array(phase).T)
        # Each frequency has its own QR. The last axis indexes control designs.
        W = H - Q @ (Q.transpose(0, 2, 1) @ H)
        powers += np.einsum("kab,kab->bk", W, W.conj()).real
        dots += np.einsum("kab,ak->bk", W.conj(), raw[idx])
        sub += np.einsum("kab,ak->bk", W[:, :, : len(sub)].conj(), dev[idx])
    weight = np.sqrt(powers.clip(1e-10))
    return dots / weight, sub / weight[: len(sub)], weight


def synthetic():
    # A real-valued mixture with a variable channel transfer and 10,000x lower tone.
    g = np.random.default_rng(99731)
    n = 241
    f = np.linspace(600, 609, n)
    t = g.uniform(-0.45, 0.45, n)
    w = g.uniform(0.05, 1.8, n)
    time = t[:, None] + np.arange(48) - 24
    mix = np.zeros_like(time)
    truth = g.normal(size=len(F)) + 1j * g.normal(size=len(F))
    for k, v in enumerate(F):
        for r, a in [(v, truth[k]), (v - 1, (f - f.mean() + 1j) * 1e4)]:
            amp = np.sinc(w * r) * np.sinc(r) * a
            mix += np.real(amp[:, None] * np.exp(PH * r * time)) / 24
    q, _, b = regress(mix, mix, f, t, w, np.zeros(n))
    err = np.max(np.abs(q[0] / b[0] - truth))
    assert err < 1e-8
    return float(err)


def alias(z, p, y, ok, m, template):
    s = z["f"][m]
    w = 2 * z["dm"] * z["dmc"] * (400 / 16384) / s**3 / z["step"]
    mu, sd = z["noise"][:, m, None]
    sig = (z["y"][m] - mu) / sd
    model = z["fit"][m] / sd
    d = z["delay"] / z["step"]
    t = d[m] - (d.min() + d.max()) / 2
    v, sub, power = regress(sig, model, s, t, w, z["row"][m] // 512)
    # A tighter 3.125 MHz model with an extra quadratic nuisance term.
    alt, _, _ = regress(sig, model, s, t, w, z["row"][m] // 128, True)
    check = dict(
        first=v[0],
        random=v[1],
        reversed=v[2],
        deviation=sub[0],
        control=sub[1],
        strength=power[0],
    )
    err = max(float(np.max(abs(a - p["alias_" + k]))) for k, a in check.items())
    assert err < 1.0e-8
    # Positive harmonics on a bin-center grid whose index zero is -24.5 + 1/64.
    origin = np.exp(PH * F * (24.5 - 1 / 64))
    obs = np.fft.rfft(y * ok)[R] * origin
    f = template * ok
    index = np.fft.rfft(f)[R] * origin
    resid = obs - index * max(0, y @ f) / max(f @ f, 1.0e-14)
    simple = cosine(v, obs)
    lags = cosine(v[0] * np.exp(-PH * np.outer(LAGS, F)), obs)
    return dict(
        correct=simple[0],
        shuffled=simple[1],
        reversed=simple[2],
        delayed=cosine(v[0] * np.exp(-PH * 8 * F), obs),
        excess=cosine(sub[0], resid),
        control=cosine(sub[1], resid),
        mean32=simple[3:].mean(),
        quad=cosine(alt[0], obs),
        quad_random=cosine(alt[1], obs),
        lag=lags.tolist(),
        max_abs_delta=err,
    )


def boxes(y, ok, reported):
    scores = []
    for w in 3 * 2 ** np.arange(8):
        win = np.ones(w)
        n = np.convolve(ok, win, "valid")
        val = np.convolve(y * ok, win, "valid") / np.sqrt(n.clip(1))
        val[n < w * 7 / 8] = -np.inf
        idx = np.argmax(val)
        scores.append((val[idx], (idx + w / 2 - 784) * TICK * 1000 / 32, w))
    snr, peak, width = max(scores, key=lambda a: a[0])
    assert abs(snr - reported["snr"]) < 1e-9 and abs(peak - reported["peak_ms"]) < 1e-9
    assert width == reported["width"] and reported["valid"] == ok.sum()
    assert ok[C].mean() == reported["coverage"] and ok.mean() == reported["whole"]
    return snr, peak


def score(y, ok, p):
    names = [k for k in p if not k.startswith("alias_")]
    assert len(names) == 29
    # Quarter-bin linear interpolation on the two grids, zero outside the endpoint centers.
    a = np.stack([p[k] for k in names])
    curves = np.zeros((len(a), 1536))
    curves[:, 1:-1:2] = 0.75 * a[:, :-1] + 0.25 * a[:, 1:]
    curves[:, 2:-1:2] = 0.25 * a[:, :-1] + 0.75 * a[:, 1:]
    live = np.flatnonzero(ok[C]) + C.start
    metrics = dict(floors={})
    for key, width in [("sharp", 0.05), ("loss", 0.10), ("broad", 0.20)]:
        st = width / (TICK * 1000 / 32)
        r = int(4 * st + 0.5)
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / st) ** 2)
        k /= k.sum()
        kernel = lambda x: np.convolve(x, k, mode="same")[live]
        truth = kernel(ok * y) / kernel(ok)
        sims = np.stack([kernel(q) for q in curves])
        energy = (sims**2).sum(axis=1)
        numerator = (sims @ truth).clip(0)
        gain = numerator / energy.clip(1e-14)
        loss = 1 - (2 * numerator - gain * energy) * gain / (truth @ truth)
        # Also evaluate the exact scale-free loss for nonzero but tiny predictions.
        for i in np.flatnonzero((energy > 0) & (energy < 1e-14)):
            exact = 1 - (numerator[i] / np.sqrt(energy[i] * float(truth @ truth))) ** 2
            metrics["floors"][key + "_" + names[i]] = dict(
                energy=energy[i], literal=exact, implementation=loss[i]
            )
        metrics[key] = dict(zip(names, loss))
    matrix = np.vstack([y, curves])
    if len(live) < 1024:
        matrix = np.array(
            [np.interp(np.arange(272, 1296), live, v[live]) for v in matrix]
        )
    else:
        matrix = matrix[:, C]
    h = (matrix - matrix.mean(axis=1, keepdims=True)) @ SPECTRUM.T
    target, A = h[0], h[1:]
    gain = (A[:, :16] @ target[:16].conj()).real.clip(0) / (abs(A[:, :16]) ** 2).sum(
        1
    ).clip(1e-14)
    scaled = gain[:, None] * A
    delta = (2 * (scaled * target.conj()).real - abs(scaled) ** 2) / np.linalg.norm(
        target
    ) ** 2
    for s, k in [
        (slice(16, 64), "above"),
        (slice(16, 32), "nearby"),
        (slice(32, 64), "far"),
    ]:
        metrics[k] = dict(zip(names, delta[:, s].sum(1)))
    return metrics, curves[names.index("spectrum_scaled")]


def run(root):
    out = {}
    print("Synthetic max complex error", synthetic(), flush=True)
    for name, g, masks, z, p, measure, o in verify_ledger(root):
        r = out[name] = dict(geometry=g)
        if not o["ok"]:
            r["failed"] = o["reason"]
            continue
        for tag in TAGS:
            y = measure[tag + "_target"]
            ok = measure[tag + "_valid"]
            preds = {
                k.split("__")[1]: v for k, v in p.items() if k.startswith(tag + "__")
            }
            snr, peak = boxes(y, ok, o["stats"][tag])
            good = ok[C].mean() >= 0.75 and (
                tag != "all" or (snr >= 8 and abs(peak) < 16 * TICK * 1000)
            )
            metrics, template = score(y, ok, preds)
            r[tag] = dict(
                snr=snr,
                peak=peak,
                eligible=bool(good),
                whole=ok.mean(),
                alias=alias(z, preds, y, ok, masks[tag], template),
                **metrics,
            )
        if len(out) % 10 == 0:
            print("Checked", len(out), flush=True)
    return out


if __name__ == "__main__":
    data = run(Path(sys.argv[1]))
    Path("derived.json").write_text(
        json.dumps(data, sort_keys=True, allow_nan=False, indent=1) + "\n"
    )
