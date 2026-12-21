"""Post hoc stress tests of the direct spectral check. Never fit a phase or lag."""

from pathlib import Path
import json, sys
import numpy as np
from inventory import STEP
from audit import F, R, PH, regress, cosine


def estimate(cache, key, tag):
    def arr(kind):
        with np.load(cache / (key + "." + kind + ".npz"), allow_pickle=False) as p:
            return dict(p)

    p = arr("forecast")
    z = arr("coarse")
    b = json.loads((cache / (key + ".beam.json")).read_text())
    target = arr("measured")[tag + "_target"]
    obs = np.fft.rfft(target)[R] * np.exp(PH * F * (24.5 - 1 / 64))
    unit = lambda y: y / np.linalg.norm(y)
    alias = p[tag + "__alias_first"]
    # Keep only the middle beam ID of each forecast triplet.
    ids = np.asarray(b["id"][b["lo"] : b["hi"]])
    mid = 1 if tag == "A" else 5
    match = np.isin(np.rint((800 - z["f"]) / STEP).astype(int), ids[ids % 8 == mid])
    f = z["f"][match]
    mu, sd = z["noise"][:, match, None]
    sig = (z["y"][match] - mu) / sd
    d = z["delay"] / z["step"]
    phase = d[match] - 0.5 * (d.min() + d.max())
    width = 2 * z["dm"] * z["dmc"] * (400 / 16384) / f**3 / z["step"]
    subset, _, _ = regress(
        sig, np.zeros_like(sig), f, phase, width, z["row"][match] // 512
    )
    # Catalog prediction alignment as a nuisance control for a generic pulse time.
    v = p[tag + "__spectrum_scaled"]
    assert np.linalg.norm(v) > 0
    peak = np.argmax(v) / 16
    # Remove catalog spectrum, time derivative and Gaussian width derivative
    # on both sides, allowing a free complex coefficient on each nuisance.
    template = np.fft.rfft(v)[R] * np.exp(PH * F * (24.5 - 1 / 32))
    Q = np.linalg.qr(template[:, None] * np.vander(F, 3))[0]
    resid = lambda a: a - Q @ (Q.conj().T @ a)
    m = [
        cosine(resid(p[tag + "__alias_" + k]), resid(obs)) for k in ["first", "random"]
    ]
    return (
        unit(alias),
        unit(obs),
        cosine(subset[0], obs),
        cosine(subset[1], obs),
        peak,
        float(match.sum()),
        m,
    )


def run(root):
    data = json.loads(Path("derived.json").read_text())
    keys = [k for k, v in data.items() if v.get("all", {}).get("eligible")]
    n = len(keys)
    output = np.zeros((n, n))
    narrow = np.zeros((n, 2))
    projected = np.zeros((n, 2))
    peak = np.zeros(n)
    channels = []
    for tag in ["A", "B"]:
        cols = zip(*(estimate(root / "cache/trial", k, tag) for k in keys))
        a, b, d, e, t, g, m = map(np.array, cols)
        projected += 0.5 * m
        output += 0.5 * (a.conj() @ b.T).real
        narrow += 0.5 * np.stack([d, e], axis=1)
        peak += 0.5 * t
        channels.extend(g)
    i = np.arange(n)
    correct = output.diagonal()
    ref = [
        np.mean([data[k][tag]["alias"]["correct"] for tag in ["A", "B"]]) for k in keys
    ]
    assert np.max(abs(correct - ref)) < 1e-10
    # Compare each true counterpart to all mismatches and to the adjacent event
    # in fitted pulse peak order. The latter exchanges pairs without replacement.
    order = np.argsort(peak, kind="stable")
    paired = np.empty(n, dtype=int)
    paired[order] = order[np.arange(n) ^ 1]
    near = output[i, paired]
    unmatched = output[~np.eye(n, dtype=bool)]
    rng = np.random.default_rng(69265)
    perms = np.argsort(rng.random((20000, n)), axis=1)
    null = output[i, perms].mean(axis=1)
    draws = rng.integers(n, size=(20000, n))
    ci = lambda x: list(np.quantile(x[draws].mean(axis=1), [0.025, 0.975]))
    pairmean = (correct - near)[order].reshape(-1, 2).mean(axis=1)
    pairdraw = rng.integers(n // 2, size=(20000, n // 2))
    out = dict(
        n=n,
        correct=correct.mean(),
        mismatched=unmatched.mean(),
        paired_peak=near.mean(),
        paired_wins=int((correct > near).sum()),
        pair_diff_ci=list(np.quantile(pairmean[pairdraw].mean(axis=1), [0.025, 0.975])),
        projected_mean=projected.mean(axis=0).tolist(),
        projected_ci=ci(projected[:, 0] - projected[:, 1]),
        median_abs_paired_offset=float(np.median(abs(peak - peak[paired]))),
        null_upper=float(np.quantile(null, 0.975)),
        null_max=float(null.max()),
        central_mean=narrow.mean(axis=0).tolist(),
        central_ci=ci(narrow[:, 0] - narrow[:, 1]),
        central_min_channels=float(min(channels)),
    )
    print(out)
    return out


if __name__ == "__main__":
    Path("challenge.json").write_text(
        json.dumps(run(Path(sys.argv[1])), indent=2) + "\n"
    )
