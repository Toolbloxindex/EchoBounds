"""Each event gets one vote, regardless of spectral samples or components."""

from common import METHODS, BLIND, AWARE
import numpy as np
from scipy.stats import binomtest


def interval(a):
    return [float(v) for v in np.quantile(a, [0.025, 0.50, 0.975])]


def matrix(events, groups, mode):
    def x(r, m):
        if mode in ("loss", "sharp", "broad"):
            return r[mode][m]
        return r["fft"][m][mode]

    return np.array(
        [
            np.mean([[x(event["scores"][g], m) for m in METHODS] for g in groups], 0)
            for event in events
        ]
    )


def rows(a, ix):
    return dict(
        mean=float(np.mean(a)),
        median=float(np.median(a)),
        wins=int(np.sum(a > 0)),
        ties=int(np.sum(a == 0)),
        sign=float(
            binomtest(
                int(np.sum(a > 0)), int(np.sum(a != 0)), 0.5, alternative="greater"
            ).pvalue
        )
        if np.any(a != 0)
        else 1.0,
        bootstrap=interval(a[ix].mean(1)),
        min_drop=float(np.min((a.sum() - a) / (len(a) - 1))),
    )


def pool_compare(mat, ix, pool):
    means = mat.mean(0)
    ids = [METHODS.index(k) for k in pool]
    sel = ids[int(np.argmin(means[ids]))]
    timed = METHODS.index("timed")

    def convert(x):
        return 1 - x[:, timed] / np.maximum(1.0e-14, x[:, ids].min(1))

    # Aggregate with an explicit sampling matrix to limit memory.
    counts = np.zeros((len(ix), len(mat)))
    np.add.at(counts, (np.arange(len(ix))[:, None], ix), 1.0)
    means_boot = counts @ mat / len(mat)
    deltas = mat[:, sel] - mat[:, timed]
    return dict(
        best=METHODS[sel],
        gain=float(1 - means[timed] / means[sel]),
        reselect=interval(convert(means_boot)),
        individual=rows(deltas, ix),
        omit_one_min=float(convert((mat.sum(0) - mat) / (len(mat) - 1)).min()),
    )


def directional(mat, ix, key, larger=False):
    a = mat[:, METHODS.index("timed")]
    b = mat[:, METHODS.index(key)]
    v = rows((a - b) if larger else (b - a), ix)
    if not larger:
        v["relative"] = float(1 - a.mean() / max(1.0e-12, b.mean()))
        v["relative_boot"] = interval(
            1 - a[ix].sum(1) / np.maximum(1.0e-14, b[ix].sum(1))
        )
    return v


def summarize(batch, groups):
    names = list(batch)
    n = len(names)
    if n < 2:
        return dict(n=n, events=names)
    events = list(batch.values())
    ix = np.random.default_rng(952719).integers(n, size=(20000, n))
    result = dict(n=n, events=names)
    for mode in ("loss", "sharp", "broad", "above", "nearby", "far"):
        mat = matrix(events, groups, mode)
        assert np.isfinite(mat).all()
        entry = dict(
            mean=dict(zip(METHODS, mat.mean(0).tolist())),
            median=dict(zip(METHODS, np.median(mat, axis=0).tolist())),
        )
        if mode in ("loss", "sharp", "broad"):
            entry.update(
                blind=pool_compare(mat, ix, BLIND),
                conventional=pool_compare(mat, ix, AWARE),
            )
        entry["timed_vs"] = {
            m: directional(mat, ix, m, mode not in ("loss", "sharp", "broad"))
            for m in (
                "blind",
                "tail_phase",
                "catalog",
                "spectrum_scaled",
                "classical_pair",
                "scramble",
                "reverse",
            )
        }
        result[mode] = entry
    eligible = {
        k: r
        for k, r in batch.items()
        if all(r["diagnostic"][g]["whole"] >= 0.9 for g in groups)
    }
    entries = list(eligible.values())
    result["alias"] = dict(n=len(entries), events=list(eligible))
    if len(entries) >= 2:
        a = {
            tag: np.array(
                [
                    np.mean([e["scores"][g]["alias"][tag] for g in groups])
                    for e in entries
                ]
            )
            for tag in (
                "correct",
                "shuffled",
                "reversed",
                "delayed",
                "excess",
                "control",
                "direction",
            )
        }
        a.update(
            contrast=a["correct"] - a["shuffled"], extra=a["excess"] - a["control"]
        )
        indices = np.random.default_rng(9929).integers(
            len(entries), size=(20000, len(entries))
        )
        result["alias"].update({k: rows(v, indices) for k, v in a.items()})
    return result


def judge(full, apart):
    # The two main decisions are independent claims. Each requires all of its criteria.
    if full["n"] < 30:
        return dict(machine="insufficient", timing="insufficient")
    test = full["loss"]
    a, b = test["blind"], test["conventional"]
    gain = a["gain"] >= 0.15 and b["gain"] >= 0.05
    lower = a["reselect"][0] > 0 and b["reselect"][0] > 0
    share = (
        a["individual"]["wins"] >= 0.60 * full["n"]
        and b["individual"]["wins"] >= 0.50 * full["n"]
    )
    out = dict(
        machine="pass" if gain and lower and share else "fail",
        ml_conditions=dict(gain=gain, lower=lower, wins=share),
    )
    if apart["n"] < 24 or apart["alias"]["n"] < 24:
        out.update(timing="insufficient")
        return out
    dis = apart["loss"]["timed_vs"]["blind"]
    skill = apart["above"]["timed_vs"]["blind"]
    alias = apart["alias"]
    prediction = (
        dis["relative"] >= 0.10
        and dis["relative_boot"][0] > 0
        and dis["wins"] >= 0.55 * apart["n"]
    )
    high = (
        skill["mean"] >= 0.005
        and skill["bootstrap"][0] > 0
        and apart["above"]["mean"]["timed"] > 0
    )
    signal = (
        alias["correct"]["mean"] >= 0.07
        and alias["correct"]["median"] > 0
        and alias["contrast"]["mean"] >= 0.05
        and alias["contrast"]["bootstrap"][0] > 0
    )
    controls = alias["correct"]["mean"] > max(
        alias["delayed"]["mean"], alias["reversed"]["mean"]
    )
    out.update(
        timing="pass" if signal and controls and prediction and high else "fail",
        timing_conditions=dict(
            signal=signal, controls=controls, prediction=prediction, high=high
        ),
    )
    return out


def report(records):
    full = {k: r for k, r in records.items() if r["status"] == "ok"}
    apart = {
        k: r
        for k, r in full.items()
        if all("failed" not in r["scores"][g] for g in ("A", "B"))
    }
    a = summarize(full, ["all"])
    b = summarize(apart, ["A", "B"])
    return dict(full=a, apart=b, decision=judge(a, b))


def show(result):
    print("decision", result["decision"])
    for scope in ("full", "apart"):
        v = result[scope]
        if v["n"] < 2:
            continue
        loss = v["loss"]
        alias = v["alias"]
        print("sample", scope, v["n"])
        print(
            "loss",
            [
                (m, round(x, 6))
                for m, x in sorted(loss["mean"].items(), key=lambda d: d[1])[:9]
            ],
        )
        for name in ("blind", "conventional"):
            print(
                name,
                loss[name]["best"],
                round(loss[name]["gain"], 6),
                np.round(loss[name]["reselect"], 5),
                loss[name]["individual"]["wins"],
            )
        print("ablation", loss["timed_vs"]["blind"])
        print("above Nyquist", v["above"]["timed_vs"]["blind"])
        if alias["n"] >= 2:
            print(
                "alias",
                alias["n"],
                [
                    (m, round(alias[m]["mean"], 4))
                    for m in (
                        "correct",
                        "shuffled",
                        "contrast",
                        "delayed",
                        "reversed",
                        "excess",
                        "extra",
                    )
                ],
                np.round(alias["contrast"]["bootstrap"], 5),
            )
