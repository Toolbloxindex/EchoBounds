"""Resample event pairs, then repeat with calendar days as the unit."""

from pathlib import Path
import numpy as np
from math import comb
import json

BLIND = "blind tail_fold gauss_fold pool smooth_pool inverse_pool".split()
AWARE = (
    "catalog positive_5 positive_18 positive_60 positive_160 gaussian staggered smooth "
    "ridge tail_phase gauss_phase spectrum_scaled fluence_scaled spectrum_legacy "
    "fluence_legacy classical_pair"
).split()
NREP = 20000


def limits(x):
    return [float(v) for v in np.quantile(x, [0.025, 0.975])]


def panel(events, tags, detail=True):
    names = list(events)
    n = len(names)
    dates, g = np.unique([k[3:11] for k in names], return_inverse=True)
    nd = len(dates)
    D = np.eye(nd)[g]
    rg = np.random.default_rng(20261221)
    # Bootstrap weights count how often an event is sampled. Day clusters stay intact.
    draw = rg.multinomial(n, [1 / n] * n, size=NREP) / n
    drawday = rg.multinomial(nd, [1 / nd] * nd, size=NREP) @ D.T
    drawday /= drawday.sum(axis=1, keepdims=True)
    wt = lambda a: a / a.sum(axis=1, keepdims=True)
    drop = wt(1 - np.eye(n))
    omit_day = wt(1 - D.T)

    def x(key, k):
        return np.array(
            [[r[tag][key][k] for tag in tags] for r in events.values()]
        ).mean(axis=1)

    def paired(a, b=None):
        # If b is provided use the ratio of means. Otherwise use the mean difference.
        calc = lambda W: W @ a if b is None else 1 - (W @ a) / (W @ b)
        d = a if b is None else b - a
        avg = calc(np.full(n, 1 / n))
        wins = int(sum(d > 0))
        loo = calc(drop)
        lod = calc(omit_day)
        report = dict(
            estimate=avg,
            wins=wins,
            event_ci=limits(calc(draw)),
            day_ci=limits(calc(drawday)),
            drop_min=float(loo.min()),
            worst_event=names[loo.argmin()],
            drop_day_min=float(lod.min()),
            worst_day=str(dates[lod.argmin()]),
            median_diff=np.median(d),
            drops_below_ten_percent=int(sum(loo < 0.1)) if b is not None else None,
        )
        if detail:
            pos = np.flatnonzero(d > 0)
            take = np.argsort(-d)[:3]
            mask = np.ones(n)
            mask[take] = 0
            signs = rg.choice([-1.0, 1.0], size=(100000, nd)) @ (d @ D)
            trials = int(np.count_nonzero(d))
            report.update(
                sign_test_one=sum(comb(trials, k) for k in range(wins, trials + 1))
                / 2**trials,
                day_sign_flip_one=(1 + int(sum(signs >= d.sum() - 1e-14))) / 100001.0,
                three_largest=[names[i] for i in take],
                drop_three=float(calc(mask / mask.sum())),
                positive_share=float(d[take].sum() / d[pos].sum()),
            )
        return report

    def family(keys):
        mat = np.stack([x("loss", k) for k in keys], axis=1)
        k = mat.mean(axis=0).argmin()
        return dict(
            best=keys[k],
            loss=mat[:, k].mean(),
            reselect_ci=limits(1 - (draw @ t) / (draw @ mat).min(axis=1)),
            fixed=paired(t, mat[:, k]),
        )

    t, b = x("loss", "timed"), x("loss", "blind")
    hi, base = x("above", "timed"), x("above", "blind")
    a = x("alias", "correct")
    report = dict(
        n=n,
        days=nd,
        timed=t.mean(),
        blind=b.mean(),
        loss=paired(t, b),
        skill=hi.mean(),
        blind_skill=base.mean(),
        benefit=paired(hi - base),
        alias_median=np.median(a),
        alias_mean=a.mean(),
        alias_ci=limits(draw @ a),
        direct=paired(a - x("alias", "shuffled")),
        controls={
            k: x("alias", k).mean()
            for k in [
                "shuffled",
                "reversed",
                "delayed",
                "quad",
                "quad_random",
                "mean32",
                "excess",
                "control",
            ]
        },
    )
    if detail:
        report.update(
            lags=x("alias", "lag").mean(axis=0).tolist(),
            best_blind=family(BLIND),
            best_aware=family(AWARE),
            residual=paired(x("alias", "excess") - x("alias", "control")),
            tighter=paired(x("alias", "quad") - x("alias", "quad_random")),
        )
        report["variants"] = {
            k: {m: x(k, m).mean() for m in events[names[0]][tags[0]]["loss"]}
            for k in ["sharp", "loss", "broad", "above", "nearby", "far"]
        }
    return report


def gates(r):
    a, b, c = r["loss"], r["benefit"], r["direct"]
    return bool(
        r["n"] >= 24
        and a["estimate"] >= 0.1
        and a["event_ci"][0] > 0
        and a["wins"] >= 0.55 * r["n"]
        and r["skill"] > 0
        and b["estimate"] >= 0.005
        and b["event_ci"][0] > 0
        and r["alias_median"] > 0
        and r["alias_mean"] >= 0.07
        and r["alias_mean"] > max(r["controls"][m] for m in ["reversed", "delayed"])
        and c["estimate"] >= 0.05
        and c["event_ci"][0] > 0
    )


def run(data):
    all_measured = {k: v for k, v in data.items() if "all" in v}
    accepted = {k: v for k, v in all_measured.items() if v["all"]["eligible"]}
    assert all(
        v[tag]["whole"] == 1 for v in all_measured.values() for tag in ["A", "B", "all"]
    )
    assert all(v[tag]["eligible"] for v in all_measured.values() for tag in ["A", "B"])
    ab = ["A", "B"]
    r = {"all": panel(accepted, ["all"]), "disjoint": panel(accepted, ab)}
    for t in ab:
        r[t] = panel(accepted, [t], False)
    r["no_snr_cut"] = panel(all_measured, ab, False)
    for k in ["window", "selected"]:
        r["no_" + k + "_bytes"] = panel(
            {j: v for j, v in accepted.items() if v["geometry"][k] == 0}, ab, False
        )
    for name, p in r.items():
        if name == "all":
            p["learned_pass"] = bool(
                p["n"] >= 30
                and all(
                    p[k]["fixed"]["wins"] >= w * p["n"]
                    and p[k]["fixed"]["estimate"] >= a
                    and p[k]["reselect_ci"][0] > 0
                    for k, w, a in [
                        ("best_blind", 0.6, 0.15),
                        ("best_aware", 0.5, 0.05),
                    ]
                )
            )
        else:
            p["timing_conditions"] = bool(r["all"]["n"] >= 30 and gates(p))
        print(
            name, p["n"], p["days"], p.get("timing_conditions", p.get("learned_pass"))
        )
        for key in ["loss", "benefit", "direct"]:
            row = p[key]
            print(
                key,
                [
                    round(float(q), 5)
                    for q in [
                        row["estimate"],
                        *row["event_ci"],
                        *row["day_ci"],
                        row["drop_min"],
                    ]
                ],
            )
    return r


if __name__ == "__main__":
    r = run(json.loads(Path("derived.json").read_text()))
    Path("inference.json").write_text(
        json.dumps(r, sort_keys=True, allow_nan=False, indent=2) + "\n"
    )
