"""Offline arithmetic verification from the published per-burst records."""

from pathlib import Path
import numpy as np
from scipy.stats import rankdata
import hashlib, json

ROOT = Path(__file__).resolve().parent.parent
DIGESTS = {
    "trial/scores.json": "6cee7ef7ffea89017c4c6bf6f70fc6d19c1a07b2da5a341a2f8d65d398c3d063",
    "trial/manifest.json": "de6e39d2b6da3686c1f26a4139a5623ff6d10e3935ba36658b6855f7b241adcc",
    "trial/receipts.json": "7adbb8bee7399fcad73a6abd4c554702ee155bfee164b671f8b683fa6bb6785b",
    "later/scores.json": "50f394b32ec5d766709fd8fcc8be4f21b623f28f29d7c6dadbef7ffab6f77dd2",
    "later/manifest.json": "b0532d5899799e2120cd88df4c01f2edaa172ff16d687e1ff420c3d778e51885",
    "later/receipts.json": "5b3b632f7fea4b58b4a2ba2cd77683b42ffd7318df616804cb6fcf573f186c38",
}
FAMILY = "catalog positive_5 positive_18 positive_60 positive_160 gaussian staggered smooth ridge tail_phase gauss_phase spectrum_scaled fluence_scaled spectrum_legacy fluence_legacy classical_pair".split()
RIVALS = "energy snr catalog network product expected agreement broad_snr fit_energy net_energy adjusted fit_strength".split()


def read(k):
    b = (ROOT / k).read_bytes()
    assert hashlib.sha256(b).hexdigest() == DIGESTS[k]
    return json.loads(b)


def eq(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-7)


def limits(x):
    return np.percentile(x, [2.5, 50, 97.5])


def resample(n, seed):
    return np.random.default_rng(seed).integers(n, size=(20000, n))


def evaluate(data, info, groups):
    records = {
        k: r
        for k, r in data.items()
        if r["status"] == "ok" and all("failed" not in r["scores"][g] for g in groups)
    }
    assert set(records) == set(info["events"])
    # Use the registered order to reproduce the same paired draws.
    names = info["events"]
    n = len(names)
    assert n == info["n"]

    def avg(field, key):
        return np.array(
            [
                np.mean([records[k]["scores"][g][field][key] for g in groups])
                for k in names
            ]
        )

    model, blind = [avg("loss", k) for k in ["timed", "blind"]]
    assert np.isfinite(model).all() and np.all(blind > 0)
    ix = resample(n, 952719)
    by = model[ix].mean(1)
    first = 1 - model.mean() / blind.mean()
    w = info["loss"]["timed_vs"]["blind"]
    eq(first, w["relative"])
    eq(limits(1 - by / blind[ix].mean(1)), w["relative_boot"])
    loss = {k: avg("loss", k) for k in FAMILY}
    rival = min(loss, key=lambda k: loss[k].mean())
    c = info["loss"]["conventional"]
    assert rival == c["best"]
    eq(1 - model.mean() / loss[rival].mean(), c["gain"])
    top = np.minimum.reduce([v[ix].mean(1) for v in loss.values()])
    eq(limits(1 - by / top), c["reselect"])
    # All included events meet the coverage cut in both cohorts.
    eligible = [
        k
        for k in names
        if all(records[k]["diagnostic"][g]["whole"] >= 0.9 for g in groups)
    ]
    assert names == eligible == info["alias"]["events"]
    x = avg("alias", "correct")
    shift = x - avg("alias", "shuffled")
    a = info["alias"]
    eq(x.mean(), a["correct"]["mean"])
    eq(shift.mean(), a["contrast"]["mean"])
    eq(limits(shift[resample(n, 9929)].mean(1)), a["contrast"]["bootstrap"])
    print(
        groups,
        n,
        "same-network gain",
        round(first, 6),
        "wins",
        sum(model < blind),
        "vs",
        rival,
        round(c["gain"], 6),
        "spectral contrast",
        round(shift.mean(), 6),
    )
    return dict(zip(names, x))


def priority(eligible, meta, agreement):
    names = eligible["events"]
    assert set(names) == set(agreement)
    n = len(names)
    h = n // 3
    target = np.array([agreement[k] for k in names])

    def rank(x):
        a = rankdata(x)
        return (a - a.mean()) / np.linalg.norm(a - a.mean())

    rho = {}
    for m in ["weighted", *RIVALS]:
        scores = np.array([meta[k]["priority"]["ranks"][m] for k in names])
        rho[m] = float(rank(scores) @ rank(target))
        t = eligible["methods"][m]
        eq(rho[m], t["rho"])
        ids = np.argsort(-scores, kind="stable")
        assert [names[i] for i in ids[:h]] == t["top"]
        eq(target[ids[:h]].mean(), t["selected"]["correct"])
        eq(target[ids[h:]].mean(), t["rest"])
    best = max(RIVALS, key=lambda k: rho[k])
    assert best == eligible["best"] == "broad_snr"
    eq(rho["weighted"] - rho[best], eligible["margin"])
    assert eligible["decision"] == "fail" and sum(eligible["criteria"].values()) == 3
    print(
        "priority",
        round(rho["weighted"], 6),
        "vs",
        best,
        round(rho[best], 6),
        "failed",
        *[k for k, v in eligible["criteria"].items() if not v],
    )


def main():
    if not __debug__:
        raise RuntimeError("Assertions are required")
    assert len(DIGESTS) == 6
    seen = set()
    for part, size in [("trial", 60), ("later", 32)]:
        read(part + "/manifest.json")
        rec = read(part + "/receipts.json")
        d = read(part + "/scores.json")
        data = d["outcomes"]
        assert len(data) == size and not (set(data) & seen)
        seen.update(data)
        f = d["summary"] if part == "trial" else d["results"]["timing"]
        print("Block", part, len(data))
        evaluate(data, f["full"], ["all"])
        truth = evaluate(data, f["apart"], ["A", "B"])
        if part == "trial":
            assert (
                f["decision"]["timing"] == "pass" and f["decision"]["machine"] == "fail"
            )
        else:
            assert f["decision"]["timing"] == f["decision"]["machine"] == "insufficient"
            priority(d["results"]["eligible"], rec["events"], truth)
    print("Verified", len(seen), "distinct held records across both blocks")


if __name__ == "__main__":
    main()
