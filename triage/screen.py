"""An exploratory split-frequency selector. Ranking sees no fast power values."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "trial"))
from common import IDS, file, unpack, verify, persist, sha
from forecast import verify_forecasts
from held import clean
from predict import coverage
from sideband import corr
import numpy as np
from scipy.stats import spearmanr
import json, argparse

TARGET = HERE / "scores.json"


def high_fraction(x):
    v = np.abs(np.fft.rfft(x)) ** 2
    return float(v[25:44].sum() / max(1e-12, v[1:44].sum()))


def predict_rank(k):
    s = json.loads(file(k, "forecast.json").read_bytes())
    a = unpack(file(k, "forecast.npz"), s["predictions"])
    data = json.loads(file(k, "coarse.json").read_bytes())
    z = unpack(file(k, "coarse.npz"), data["arrays"])
    m = json.loads(file(k, "beam.json").read_bytes())
    f = np.array(m["f"])[slice(*s["range"])]
    use = coverage(z, np.sort(f))
    y = clean(z)[0][use].sum(0) / np.sqrt(use.sum())
    sn = max(
        np.convolve(y, np.ones(r) / np.sqrt(r), "valid").max() for r in [1, 2, 4, 8, 16]
    )
    x = a["A__alias_first"]
    v = a["B__alias_first"]
    return dict(
        split=corr(x, v),
        coherent=float(np.real(np.vdot(x, v))),
        energy=float(np.linalg.norm(a["all__alias_first"]) ** 2),
        snr=float(sn),
        catalog=high_fraction(a["all__spectrum_scaled"]),
        network=high_fraction(a["all__timed"]),
        shuffled=corr(a["A__alias_random"], a["B__alias_random"]),
        reversed=corr(a["A__alias_reversed"], a["B__alias_reversed"]),
    )


def evaluate(ranks, obs, weak):
    names = [
        k
        for k in IDS
        if obs[k]["status"] == "ok"
        or (weak and obs[k]["status"] == "reference SNR below eight")
    ]
    n = len(names)
    count = n // 3

    def alias(k, field):
        return np.mean([obs[k]["scores"][g]["alias"][field] for g in ["A", "B"]])

    def delta(k, metric):
        sign = 1 if metric == "loss" else -1

        def value(g, f):
            r = obs[k]["scores"][g]
            return r[metric][f] if metric == "loss" else r["fft"][f]["above"]

        return np.mean(
            [sign * (value(g, "blind") - value(g, "timed")) for g in ["A", "B"]]
        )

    truth = np.array([alias(k, "correct") for k in names])
    controls = {
        x: np.array([alias(k, x) for k in names])
        for x in ["shuffled", "reversed", "delayed", "excess"]
    }
    controls.update(
        {x: np.array([delta(k, x) for k in names]) for x in ["loss", "fft"]}
    )
    ix = np.random.default_rng(120761).integers(n, size=(20000, n))
    out = {}
    boot = {}
    for method in next(iter(ranks.values())):
        score = np.array([ranks[k][method] for k in names])
        assert np.isfinite(score).all()
        best = np.argsort(-score, kind="stable")
        ixsort = np.take_along_axis(
            ix, np.argsort(-score[ix], axis=1, kind="stable"), axis=1
        )
        lo = best[:count]
        hi = best[count:]
        top = truth[lo].mean()
        rest = truth[hi].mean()
        ordered = truth[ixsort]
        boot[method] = ordered[:, :count].mean(1)
        gain = boot[method] - ordered[:, count:].mean(1)
        out[method] = dict(
            top=float(top),
            rest=float(rest),
            gain=float(top - rest),
            boot=np.quantile(gain, [0.025, 0.50, 0.975]).tolist(),
            positive=float(np.mean(gain > 0)),
            names=[names[i] for i in lo],
            spearman=float(spearmanr(score, truth).statistic),
            controls={k: float(v[lo].mean()) for k, v in controls.items()},
        )
    primary = out["split"]
    group = ("energy", "snr", "catalog")
    best = max(group, key=lambda k: out[k]["top"])
    diff = primary["top"] - out[best]["top"]
    interval = np.quantile(
        boot["split"] - np.maximum.reduce([boot[s] for s in group]), [0.025, 0.5, 0.975]
    )
    good = (
        primary["top"] >= 0.35
        and primary["gain"] >= 0.20
        and diff >= 0.03
        and primary["positive"] >= 0.95
    )
    return dict(
        n=n,
        methods=out,
        best=best,
        delta=diff,
        bootstrap=interval.tolist(),
        passes=good,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--record", action="store_true")
    cli = parser.parse_args()
    verify()
    verify_forecasts()
    ranks = {k: predict_rank(k) for k in IDS}
    check = sha(json.dumps(ranks, sort_keys=True).encode())
    observed = json.loads((BASE / "trial/scores.json").read_bytes())["outcomes"]
    out = dict(ranks=ranks, digest=check)
    for label, weak in [("main", False), ("low", True)]:
        q = evaluate(ranks, observed, weak)
        out[label] = q
        print(
            label, q["n"], q["passes"], q["best"], round(q["delta"], 5), q["bootstrap"]
        )
        for name, row in q["methods"].items():
            print(
                name,
                [
                    round(row[t], 5)
                    for t in ("top", "rest", "gain", "positive", "spearman")
                ],
                round(row["controls"]["loss"], 5),
                round(row["controls"]["fft"], 5),
            )
    if cli.record:
        persist(TARGET, out)
    else:
        assert json.loads(TARGET.read_bytes()) == out


if __name__ == "__main__":
    main()
