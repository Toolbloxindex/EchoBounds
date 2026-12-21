"""Cross-channel checks with independently verifiable inequalities."""

import argparse, json, hashlib, math
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import numpy as np
from cone import fit_weight, rectangular, lags, signs
from prepare import CROP, OFF, TICK, records, profile, split
from fetch import PUBLIC

ROOT = Path(__file__).resolve().parent
SCORES = ROOT / "tables" / "audit.json"
WIDTH = CROP.stop - CROP.start


def models(k):
    t = F(str(PUBLIC[k]["lag_ms"]))
    q = F(str(PUBLIC[k]["ratio"]))
    base = (1 / q,)
    wide = (10 / (11 * q), 10 / (9 * q))
    ds = lags((t, t), TICK)
    coarse = lags((t - F("0.5"), t + F("0.5")), TICK)
    return {
        "point": (ds, base),
        "ratio": (ds, wide),
        "delay": (coarse, base),
        "both": (coarse, wide),
        "floor": ((ds[0],), base),
        "ceiling": ((ds[-1],), base),
    }


def unit(w, ns=len(OFF)):
    # If independent, stationary, and homoscedastic, this is in noise units.
    u = np.asarray(w, float)
    return u / np.sqrt(
        (u * u).sum(-1, keepdims=True) + u.sum(-1, keepdims=True) ** 2 / ns
    )


@lru_cache(maxsize=24)
def boxes(ds, r):
    names = []
    zs = []
    d = max(ds)
    for i in range(d, WIDTH - d):
        for j in range(i + 1, min(i + 6, WIDTH - d) + 1):
            names.append([i + CROP.start, j + CROP.start])
            zs.append(rectangular(WIDTH, i, j, ds, r))
    return names, zs, unit(zs)


def choose(z, ds, ratios):
    candidates = []
    for height in (0.0, 0.5, 1.0):
        _, w = fit_weight(z + height, ds, ratios)
        if w is not None and max(w) > 0:
            candidates.append((float(z @ unit(w)), "dual", height, w))
    if len(ratios) == 1:
        names, zs, directions = boxes(ds, ratios[0])
        metric = directions @ z
        j = int(np.argmax(metric))
        candidates.append((float(metric[j]), "box", names[j], zs[j]))
    if not candidates:
        return None
    best = max(candidates, key=lambda v: v[0])
    score, kind, variant, w = best
    check = signs(w, ds, ratios)
    if check > 0:
        raise ValueError("invalid sign")
    return dict(train=score, kind=kind, variant=variant, w=w, sign=check)


def control(z, u):
    # All placements wholly inside one off window. Exclude its support when
    # estimating the mean and variance. The shifts are strongly dependent.
    vals = []
    for begin in (0, 106):
        for i in range(begin, begin + 56 - WIDTH + 1):
            other = z[OFF[(OFF < i) | (OFF >= i + WIDTH)]]
            b = (z[i : i + WIDTH] - other.mean()) / other.std(ddof=1)
            vals.append(float(b @ unit(u, len(other))))
    return dict(
        n=len(vals),
        median=float(np.median(vals)),
        min=min(vals),
        max=max(vals),
        sd=float(np.std(vals, ddof=1)),
    )


def evaluate(x, y, ds, ratios):
    trial = choose(x[CROP], ds, ratios)
    if trial is None:
        return None
    w = trial["w"]
    c = unit(w)
    score = float(c @ y[CROP])
    # Put an upper bound on the instability when the unsubtracted baseline
    # differs from the estimated one by one standard error of its mean.
    se = abs(float(c.sum())) / math.sqrt(len(OFF))
    off = control(y, w)
    trial.update(score=score, baseline_price=se, off=off)
    return trial


def two_windows(z, t, k):
    p = PUBLIC[k]
    # The paper reports brighter / fainter. These fixed means are descriptive.
    j1, j2 = [int(np.argmin(abs(t - s * p["lag_ms"] / 2))) for s in (-1, 1)]
    out = []
    for width in (2, 3):
        windows = [
            np.sort(np.argsort(abs(t - s * p["lag_ms"] / 2))[:width]) for s in (-1, 1)
        ]
        a, b = [float(z[w].sum()) for w in windows]
        r = 1 / p["ratio"]
        sd = math.sqrt(width * (1 + r * r) + width**2 * (1 - r) ** 2 / len(OFF))
        out.append(
            dict(
                width=width,
                windows=[w.tolist() for w in windows],
                j1=j1,
                j2=j2,
                leading=a,
                trailing=b,
                deficit=(r * a - b) / sd,
            )
        )
    return out


def evaluate_event(k):
    data = records(k)
    params = PUBLIC[k]
    z, d = profile(data["y"])
    hy = models(k)
    grid = {
        m: dict(lags=[int(v) for v in ds], ratios=list(map(str, rs)))
        for m, (ds, rs) in hy.items()
    }
    out = dict(
        quote=params,
        meta=data["metadata"],
        profile=d,
        grid=grid,
        window=two_windows(z, data["t"], k),
        partitions={},
        full_descriptive={},
    )
    for name, (ds, ratio) in hy.items():
        out["full_descriptive"][name] = evaluate(z, z, ds, ratio)
    for name, keep in split(k, data).items():
        a, ai = profile(data["y"][keep])
        b, bi = profile(data["y"][~keep])
        diag = dict(
            first=ai, second=bi, off_corr=float(np.corrcoef(a[OFF], b[OFF])[0, 1])
        )
        for role, (x, y) in {"forward": (a, b), "reverse": (b, a)}.items():
            diag[role] = {
                m: evaluate(x, y, ds, ratios) for m, (ds, ratios) in hy.items()
            }
        out["partitions"][name] = diag
    out["mark"] = all(
        p is not None and p["score"] >= 4
        for p in (
            out["partitions"][n]["forward"]["point"] for n in ("stripe64", "stripe256")
        )
    )
    return out


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stable(x):
    if isinstance(x, float):
        if not math.isfinite(x):
            raise ArithmeticError("nonfinite outcome")
        return round(x, 7)
    if isinstance(x, list):
        return [stable(v) for v in x]
    if isinstance(x, dict):
        return {k: stable(v) for k, v in x.items()}
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--preview", action="store_true")
    a = p.parse_args()
    res = {
        "code": {
            f: sha(ROOT / f)
            for f in ("cone.py", "prepare.py", "audit.py", "SCREEN.md", "fetch.py")
        },
        "events": {k: evaluate_event(k) for k in PUBLIC},
    }
    for k, item in res["events"].items():
        print(k, item["meta"], item["profile"])
        print("Fixed windows", item["window"])
        for name, part in item["partitions"].items():
            print(name, "background correlation", round(part["off_corr"], 3))
            for role in ("forward", "reverse"):
                row = part[role]
                print(
                    role,
                    {
                        n: None if m is None else round(m["score"], 3)
                        for n, m in row.items()
                    },
                )
        print(
            "Full, descriptive only",
            {
                n: None if m is None else round(m["score"], 3)
                for n, m in item["full_descriptive"].items()
            },
        )
        print("Mark", item["mark"])
    raw = (
        json.dumps(stable(res), indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    if a.record:
        SCORES.parent.mkdir(exist_ok=True)
        with SCORES.open("xb") as f:
            f.write(raw)
    if a.check:
        if raw != SCORES.read_bytes():
            raise ValueError("Replay diverged")
        print("PASS identical design, integer checks and cross-scores")
    print(hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
