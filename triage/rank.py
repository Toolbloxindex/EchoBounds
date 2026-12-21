"""Compare a standalone priority score against high-rate agreement on known events."""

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
from feature import network, rank
import json, argparse, numpy as np

TARGET = HERE / "rank.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--record", action="store_true")
    cli = parser.parse_args()
    verify()
    verify_forecasts()
    model = network()
    ranks = {}
    for k in IDS:
        meta = json.loads(file(k, "coarse.json").read_bytes())
        z = unpack(file(k, "coarse.npz"), meta["arrays"])
        ranks[k] = rank(z, meta["params"], model)
    print("Computed all intensity-only ranks", flush=True)
    check = sha(json.dumps(ranks, sort_keys=True).encode())
    observed = json.loads((BASE / "trial/scores.json").read_bytes())["outcomes"]
    out = dict(ranks=ranks, digest=check)
    for label, weak in [("main", False), ("low", True)]:
        q = evaluate(
            {k: dict(**a, split=a["energy"]) for k, a in ranks.items()}, observed, weak
        )
        m = q["methods"]
        del m["split"]
        top = m["energy"]
        competitor = max(("snr", "catalog", "network"), key=lambda k: m[k]["spearman"])
        diff = top["spearman"] - m[competitor]["spearman"]
        selected = top["names"]
        losses = [
            np.mean(
                [
                    observed[k]["scores"][g]["loss"][method]
                    for k in selected
                    for g in ["A", "B"]
                ]
            )
            for method in ["timed", "blind"]
        ]
        rel = float(1 - losses[0] / losses[1])
        passed = (
            top["spearman"] >= 0.5
            and diff >= 0.08
            and top["top"] >= 0.34
            and top["gain"] >= 0.20
            and top["positive"] >= 0.95
            and rel > 0
            and top["controls"]["fft"] > 0
        )
        out[label] = dict(
            n=q["n"],
            methods=m,
            competitor=competitor,
            rho_difference=diff,
            relative=rel,
            passes=passed,
        )
        print(label, q["n"], passed, competitor, diff, rel)
        for t, r in m.items():
            print(
                t,
                [
                    round(r[h], 5)
                    for h in ("top", "rest", "gain", "positive", "spearman")
                ],
                round(r["controls"]["loss"], 5),
                round(r["controls"]["fft"], 5),
            )
    if cli.record:
        persist(TARGET, out)
    else:
        assert json.loads(TARGET.read_bytes()) == out


if __name__ == "__main__":
    main()
