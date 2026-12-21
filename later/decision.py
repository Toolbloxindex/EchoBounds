"""Event-level inference and fixed prospective priority gate."""

import numpy as np
from scipy.stats import rankdata, spearmanr
from summary import report

RIVALS = (
    "energy",
    "snr",
    "catalog",
    "network",
    "product",
    "expected",
    "agreement",
    "broad_snr",
    "fit_energy",
    "net_energy",
    "adjusted",
    "fit_strength",
)
NULLS = ("weighted_null", "weighted_reverse", "shuffled", "reversed")


def intervals(values):
    return np.quantile(values, [0.025, 0.50, 0.975]).tolist()


def ranked(a):
    rows = rankdata(a, axis=1)
    rows = rows - rows.mean(1, keepdims=True)
    return rows / np.linalg.norm(rows, axis=1).clip(1e-14)[:, None]


def grade(names, ranks, truth):
    n = len(names)
    if n < 9:
        return dict(n=n, events=names)
    h = n // 3
    x = np.array([truth[k]["correct"] for k in names])
    assert np.isfinite(x).all()
    ix = np.random.default_rng(349924).integers(n, size=(20000, n))
    real = ranked(x[ix])
    methods = {}
    rep = {}
    for key in ("weighted",) + RIVALS + NULLS:
        v = np.array([ranks[k][key] for k in names])
        assert np.isfinite(v).all()
        ids = np.argsort(-v, kind="stable")
        top = ids[:h]
        bottom = ids[h:]
        boot = np.take_along_axis(ix, np.argsort(-v[ix], axis=1, kind="stable"), axis=1)
        vals = x[boot]
        b_top = vals[:, :h].mean(1)
        b_diff = b_top - vals[:, h:].mean(1)
        v_rank = ranked(v[ix])
        rep[key] = np.sum(real * v_rank, axis=1)

        def mean(field):
            return float(np.mean([truth[names[i]][field] for i in top]))

        groups = {field: mean(field) for field in next(iter(truth.values()))}
        groups["relative"] = float(1 - groups["timed"] / max(1e-15, groups["blind"]))
        methods[key] = dict(
            rho=float(spearmanr(v, x).statistic)
            if np.ptp(v) > 0 and np.ptp(x) > 0
            else 0.0,
            interval=intervals(rep[key]),
            top=[names[i] for i in top],
            selected=groups,
            rest=float(np.mean(x[bottom])),
            difference=float(np.mean(x[top]) - np.mean(x[bottom])),
            gap_boot=intervals(b_diff),
        )
    w = methods["weighted"]
    best = max(RIVALS, key=lambda k: methods[k]["rho"])
    delta = w["rho"] - methods[best]["rho"]
    interval = intervals(rep["weighted"] - np.maximum.reduce([rep[k] for k in RIVALS]))
    tests = dict(
        rank=w["rho"] >= 0.5,
        contrast=w["difference"] >= 0.15,
        confidence=w["gap_boot"][0] > 0,
        agreement=w["selected"]["correct"] >= 0.35,
        phase=w["selected"]["correct"] >= w["selected"]["shuffled"] + 0.15,
        timing=w["selected"]["relative"] > 0 and w["selected"]["skill"] > 0,
        advantage=delta >= 0.05,
    )
    return dict(
        n=n,
        events=names,
        methods=methods,
        best=best,
        margin=float(delta),
        reselect=interval,
        criteria=tests,
        decision="insufficient"
        if n < 20
        else ("pass" if all(tests.values()) else "fail"),
        superiority=bool(interval[0] > 0 and n >= 20 and all(tests.values())),
    )


def summarize(records, ranks):
    clock = report(records)
    eligible = clock["apart"].get("alias", {}).get("events", [])
    expanded = [
        k
        for k, r in records.items()
        if r["status"] in ("ok", "reference SNR below eight")
        and all(
            r["diagnostic"][g]["whole"] >= 0.90
            and "failed" not in r["scores"][g]
            and "correct" in r["scores"][g]["alias"]
            for g in ["A", "B"]
        )
    ]
    assert set(eligible) <= set(expanded)
    marks = {}
    for k in expanded:
        s = records[k]["scores"]

        def avg(f):
            return float(np.mean([f(s[g]) for g in ["A", "B"]]))

        marks[k] = {
            t: avg(lambda e: e["alias"][t])
            for t in ("correct", "shuffled", "delayed", "reversed", "excess")
        }
        marks[k].update(
            timed=avg(lambda e: e["loss"]["timed"]),
            blind=avg(lambda e: e["loss"]["blind"]),
            skill=avg(
                lambda e: e["fft"]["timed"]["above"] - e["fft"]["blind"]["above"]
            ),
        )
    a = grade(eligible, ranks, marks)
    b = grade(expanded, ranks, marks)
    accessible = [k for k in records if k in ranks]
    picks = sorted(accessible, key=lambda k: -ranks[k]["weighted"])[
        : len(accessible) // 3
    ]
    outside = [k for k in accessible if k not in picks]

    def report_set(ids):
        v = [marks[k]["correct"] if k in eligible else 0.0 for k in ids]
        return dict(
            names=ids,
            qualified=sum(k in eligible for k in ids),
            yield_zero=float(np.mean(v)) if v else 0.0,
        )

    return dict(
        eligible=a,
        sensitivity=b,
        marks=marks,
        unfiltered=dict(top=report_set(picks), rest=report_set(outside)),
        timing=clock,
    )


def show(q):
    for name in ["eligible", "sensitivity"]:
        r = q[name]
        print(name, r["n"], r.get("decision", "insufficient"), r.get("criteria"))
        if "methods" not in r:
            continue
        for key in ["weighted", r["best"], "weighted_null", "weighted_reverse"]:
            v = r["methods"][key]
            print(
                key,
                round(v["rho"], 5),
                round(v["selected"]["correct"], 5),
                round(v["rest"], 5),
                round(v["selected"]["relative"], 5),
                round(v["selected"]["skill"], 5),
            )
        print("margin", r["margin"], r["reselect"])
    print("strict clock repeat", q["timing"]["decision"])
    print("operational", q["unfiltered"])
