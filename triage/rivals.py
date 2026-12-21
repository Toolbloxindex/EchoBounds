"""Known-cohort challenge. Can measured alias energy outperform knowledge of the fit?"""

from screen import (
    HERE,
    BASE,
    IDS,
    file,
    unpack,
    verify,
    persist,
    sha,
    verify_forecasts,
    evaluate,
)
from feature import score
from held import clean
from sideband import regress, corr
import numpy as np
from scipy.stats import rankdata
import json, argparse

TARGET = HERE / "rivals.json"


def more(z, rank):
    obs, phase = clean(z)
    f = z["f"]
    spread = (
        2
        * float(z["dmc"])
        * float(z["dm"])
        * (400.0 / 16384)
        / (f**3 * float(z["step"]))
    )
    fit = z["fit"] / z["noise"][1, :, None]
    strength = np.maximum(z["fit"], 0).sum(axis=1) / z["noise"][1]
    strength /= max(np.sqrt(np.mean(strength**2)), 1e-10)
    wt, h = regress(obs * strength[:, None], phase, f, z["row"], spread, 12530)
    given, _ = regress(fit * strength[:, None], phase, f, z["row"], spread, 12530)
    assert score(wt["first"]) == rank["weighted"]
    sq = float(np.sum(fit * fit))
    p = score(given["first"])
    alt = float(np.mean(h["first"])) / len(f)
    return dict(
        **rank,
        expected=p,
        agreement=corr(given["first"], wt["first"]),
        broad_snr=sq,
        fit_energy=sq * rank["catalog"],
        net_energy=sq * rank["network"],
        adjusted=sq * rank["catalog"] * alt,
        fit_strength=float(np.real(np.vdot(given["first"], wt["first"])))
        / np.sqrt(max(p, 1e-10)),
        weighted_null=score(wt["random"]),
        weighted_reverse=score(wt["reversed"]),
    )


def rank_boot(v, ix):
    x = rankdata(v[ix], axis=1)
    x -= x.mean(1, keepdims=True)
    return x / np.linalg.norm(x, axis=1)[:, None]


def grade(ranks, obs, weak):
    names = [
        k
        for k in IDS
        if obs[k]["status"] == "ok"
        or (weak and obs[k]["status"] == "reference SNR below eight")
    ]
    n = len(names)
    truth = np.array(
        [
            np.mean([obs[k]["scores"][g]["alias"]["correct"] for g in ["A", "B"]])
            for k in names
        ]
    )
    res = evaluate(
        {k: dict(**a, split=a["weighted"]) for k, a in ranks.items()}, obs, weak
    )
    m = res["methods"]
    del m["split"]
    group = [
        k
        for k in m
        if k
        not in ("weighted", "weighted_null", "weighted_reverse", "shuffled", "reversed")
    ]
    best = max(group, key=lambda k: m[k]["spearman"])
    top = m["weighted"]
    diff = top["spearman"] - m[best]["spearman"]
    ix = np.random.default_rng(88234).integers(n, size=(20000, n))
    target = rank_boot(truth, ix)

    def rho(key):
        return (target * rank_boot(np.array([ranks[k][key] for k in names]), ix)).sum(1)

    observed = rho("weighted")
    regap = observed - np.maximum.reduce([rho(a) for a in group])
    passed = (
        top["spearman"] >= 0.5
        and diff >= 0.05
        and top["top"] >= 0.35
        and top["gain"] >= 0.15
        and top["boot"][0] > 0
    )
    return dict(
        n=n,
        methods=m,
        best=best,
        delta=diff,
        bootstrap=np.quantile(regap, [0.025, 0.5, 0.975]).tolist(),
        passes=passed,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--record", action="store_true")
    cli = parser.parse_args()
    verify()
    verify_forecasts()
    ranks = {}
    first = json.loads((HERE / "rank.json").read_bytes())["ranks"]
    for k in IDS:
        meta = json.loads(file(k, "coarse.json").read_bytes())
        z = unpack(file(k, "coarse.npz"), meta["arrays"])
        ranks[k] = more(z, first[k])
    print("Computed intensity-only challengers", flush=True)
    observed = json.loads((BASE / "trial/scores.json").read_bytes())["outcomes"]
    out = dict(ranks=ranks, digest=sha(json.dumps(ranks, sort_keys=True).encode()))
    for label, weak in [("main", False), ("low", True)]:
        q = grade(ranks, observed, weak)
        out[label] = q
        print(label, q["n"], q["passes"], q["best"], q["delta"], q["bootstrap"])
        for t, r in sorted(q["methods"].items(), key=lambda kv: -kv[1]["spearman"]):
            print(
                t,
                [
                    round(r[h], 5)
                    for h in ("top", "rest", "gain", "positive", "spearman")
                ],
            )
    if cli.record:
        persist(TARGET, out)
    else:
        assert json.loads(TARGET.read_bytes()) == out


if __name__ == "__main__":
    main()
