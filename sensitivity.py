"""Fixed simulation screen conditional on two published candidate settings."""

import argparse, hashlib, json
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from audit import choose, unit, models, boxes
from cone import distance
from prepare import CROP, OFF, TICK, records
from fetch import PUBLIC

ROOT = Path(__file__).resolve().parent
WIDTH = CROP.stop - CROP.start
PLAN = ROOT / "SENSITIVITY.md"
SCORES = ROOT / "tables/sensitivity.json"
SIMPLE = ("flux", "pair", "peak", "freescale", "rect")
ADVANCED = ("held", "nnls")
ALL = SIMPLE + ADVANCED
MIX = ("morphology", "lag", "ratio")
FAMILIES = ("single", "near", "overlap")


def loguniform(g, n, a, b):
    return np.exp(g.uniform(np.log(a), np.log(b), n))


def integrate(mean, sigma):
    t = np.arange(WIDTH + 1) - 0.5
    x = (t[None, :] - mean[:, None]) / sigma[:, None]
    return np.diff(ndtr(x), axis=1)


def signals(k, rng, n, altered):
    assert n % 3 == 0
    d = PUBLIC[k]["lag_ms"] / float(TICK)
    r = 1.0 / PUBLIC[k]["ratio"]
    mode = rng.permutation(np.arange(n) % 3)
    kind = rng.permutation(np.arange(n) % 3)
    t0 = (WIDTH - 1 - d) / 2 + rng.uniform(-0.6, 0.6, n)
    width = lambda: loguniform(rng, n, 0.18, 1.65)
    a, b = width(), width()
    offset = lambda: np.where(
        mode == 2,
        d * rng.uniform(0.7, 1.3, n),
        rng.choice([-1.0, 1.0], n) * rng.uniform(0.5, 2.4, n),
    )
    e = offset()
    amp = (mode != 0) * rng.uniform(0.2, 0.9, n)

    def train(t, x, w, u):
        return integrate(t, x) + amp[:, None] * integrate(t + u, w)

    first = train(t0, a, b, e)
    late = train(t0 + d, a, b, e) * r
    norm = np.linalg.norm(first + late, axis=1)
    gain = loguniform(rng, n, 15.0, 65.0) / norm
    if altered:
        shape = train(t0 + d, width(), width(), offset()) * r
        delay = (
            train(
                t0 + d + rng.choice([-1.0, 1.0], n) * rng.uniform(0.7, 2.0, n), a, b, e
            )
            * r
        )
        ratio = late * rng.choice([0.5, 1.75], n)[:, None]
        late = np.where(
            kind[:, None] == 0, shape, np.where(kind[:, None] == 1, delay, ratio)
        )
    return (first + late) * gain[:, None], mode, kind


def blocks(k):
    z = records(k)
    stripes = z["indices"] // 64
    parts = []
    for parity in [0, 1]:
        ids = np.unique(stripes[stripes % 2 == parity])
        y = np.stack([z["y"][stripes == j][:, OFF].sum(0) for j in ids])
        assert len(y) >= 20
        parts.append(y - y.mean(1, keepdims=True))
    return parts


def noise(rng, n, x):
    if x is None:
        off = rng.normal(size=(n, len(OFF)))
        series = rng.normal(size=(n, WIDTH))
    else:
        z = rng.choice([-1.0, 1.0], size=(n, len(x))) @ x
        start = rng.integers(2, size=n) * 56 + rng.integers(57 - WIDTH, size=n)
        ix = start[:, None] + np.arange(WIDTH)
        series = z[np.arange(n)[:, None], ix]
        mask = np.ones(z.shape, bool)
        mask[np.arange(n)[:, None], ix] = False
        off = z[mask].reshape(n, -1)
    return (series - off.mean(1, keepdims=True)) / off.std(1, ddof=1, keepdims=True)


def conventional(k, z):
    d = PUBLIC[k]["lag_ms"] / float(TICK)
    r = 1.0 / PUBLIC[k]["ratio"]
    a = (WIDTH - 1 - d) / 2
    b = a + d

    def fixed(center):
        j = np.argsort(abs(np.arange(WIDTH) - center))[:3]
        return z[:, j].sum(1)

    def window(center):
        t = np.arange(-3, 4) + center
        j = t.astype(int)
        dd = t - j
        return z[:, j] * (1 - dd) + z[:, j + 1] * dd

    first = window(a)
    late = window(b)
    e = late - r * first
    fit = np.clip((first * late).sum(1) / np.maximum(1e-8, (first**2).sum(1)), 0.0, 2.0)
    free = late - fit[:, None] * first
    ds, rs = models(k)["point"]
    return dict(
        flux=np.abs(r * fixed(a) - fixed(b)),
        pair=np.linalg.norm(e, axis=1),
        peak=np.max(abs(e), axis=1),
        freescale=np.linalg.norm(free, axis=1) / np.sqrt(1 + fit**2),
        rect=np.max(z @ boxes(ds, rs[0])[2].T, axis=1),
    )


def simulate(k, stripes, seed, n, altered):
    rng = np.random.default_rng(seed)
    v, mode, kind = signals(k, rng, n, altered)
    x = v / np.sqrt(2) + noise(rng, n, stripes[0])
    y = v / np.sqrt(2) + noise(rng, n, stripes[1])
    z = (x + y) / np.sqrt(2)
    result = conventional(k, z)
    ds, rs = models(k)["point"]
    if not altered:
        for i in range(32):
            assert distance(v[i], ds, rs)[0] < 1.0e-7
    held = np.empty(n)
    nnls = np.empty(n)
    for i in range(n):
        trial = choose(x[i], ds, rs)
        held[i] = -100 if trial is None else float(y[i] @ unit(trial["w"]))
        nnls[i] = distance(z[i], ds, rs)[0]
    result.update(held=held, nnls=nnls)
    return result, mode, kind


def run(k, empirical, j):
    stripes = blocks(k) if empirical else (None, None)
    seed = 1861912 + j * 5
    cal, _, _ = simulate(k, stripes, seed, 2400, False)
    thresholds = {m: float(np.quantile(cal[m], 0.995, method="higher")) for m in ALL}
    fresh, p, _ = simulate(k, stripes, seed + 1, 1200, False)
    negative, a, c = simulate(k, stripes, seed + 2, 1200, True)
    result = {}
    for m in ALL:
        false = fresh[m] > thresholds[m]
        hit = negative[m] > thresholds[m]
        result[m] = dict(
            threshold=round(thresholds[m], 8),
            false=int(false.sum()),
            hit=int(hit.sum()),
            valid=bool(false.sum() <= 12),
            false_by_family={
                f: int(false[p == u].sum()) for u, f in enumerate(FAMILIES)
            },
            hit_by_family={f: int(hit[a == u].sum()) for u, f in enumerate(FAMILIES)},
            hit_by_change={f: int(hit[c == u].sum()) for u, f in enumerate(MIX)},
        )
    label = k + ("_observed" if empirical else "_normal")
    print(label, [(m, s["false"], s["hit"]) for m, s in result.items()], flush=True)
    return label, result


def compare(tables):
    tot = 1200 * len(tables)
    valid = {m: all(s[m]["valid"] for s in tables.values()) for m in ALL}
    hits = {m: sum(s[m]["hit"] for s in tables.values()) for m in ALL}

    def best(pool):
        return max((m for m in pool if valid[m]), key=hits.get, default=None)

    simple, method = best(SIMPLE), best(ADVANCED)
    score = dict(n=tot, eligible=valid, hit=hits, baseline=simple, candidate=method)
    if simple is None:
        return dict(**score, decision="inconclusive")
    if method is None:
        return dict(**score, decision="stop")
    gain = hits[method] - hits[simple]
    empirical = all(
        s[method]["hit"] > s[simple]["hit"]
        for k, s in tables.items()
        if k.endswith("_observed")
    )
    return dict(
        **score,
        excess=gain,
        empirical=empirical,
        decision="promising" if empirical and gain * 100 >= tot * 15 else "stop",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    cases = [(k, v) for k in PUBLIC for v in (False, True)]
    result = dict(run(k, v, j) for j, (k, v) in enumerate(cases))
    comparison = compare(result)
    print(comparison)
    body = (
        json.dumps(
            dict(
                plan_sha256=hashlib.sha256(PLAN.read_bytes()).hexdigest(),
                calibration_per_scenario=2400,
                valid_per_scenario=1200,
                alternatives_per_scenario=1200,
                scenarios=result,
                comparison=comparison,
            ),
            sort_keys=True,
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )
    if a.check:
        assert body == SCORES.read_text()
        print("matched records")
    else:
        with SCORES.open("x", encoding="utf8", newline="\n") as f:
            f.write(body)


if __name__ == "__main__":
    main()
