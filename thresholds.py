"""Independent draws with a stricter calibration for the high-power competitor.

This challenge uses no new physical observations. All thresholds are frozen
before measuring positive and negative evaluation frequencies.
"""

import json, hashlib, argparse
from sensitivity import ROOT, PUBLIC, ALL, blocks, simulate, compare
import numpy as np

OUT = ROOT / "tables/thresholds.json"
N_CAL = 6000
N_TEST = 3000


def run(k, empirical, j):
    stripes = blocks(k) if empirical else (None, None)
    seed = 776391 + j * 11
    cal, _, _ = simulate(k, stripes, seed, N_CAL, False)
    t = {m: float(np.quantile(cal[m], 0.998, method="higher")) for m in ALL}
    fresh, p, _ = simulate(k, stripes, seed + 1, N_TEST, False)
    negative, a, c = simulate(k, stripes, seed + 2, N_TEST, True)
    result = {}
    for m in ALL:
        false = fresh[m] > t[m]
        hit = negative[m] > t[m]
        result[m] = dict(
            threshold=round(t[m], 8),
            false=int(false.sum()),
            hit=int(hit.sum()),
            valid=bool(false.sum() <= N_TEST // 100),
            false_by_family=[int(false[p == u].sum()) for u in range(3)],
            hit_by_family=[int(hit[a == u].sum()) for u in range(3)],
            hit_by_change=[int(hit[c == u].sum()) for u in range(3)],
        )
    label = k + ("_observed" if empirical else "_normal")
    print(label, [(m, s["false"], s["hit"]) for m, s in result.items()], flush=True)
    return label, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    cases = [(k, v) for k in PUBLIC for v in (False, True)]
    result = dict(run(k, v, j) for j, (k, v) in enumerate(cases))
    summary = compare(result)
    summary["n"] = N_TEST * len(cases)
    if not summary["eligible"]["rect"]:
        summary["decision"] = "inconclusive"
    elif summary["candidate"] is None:
        summary["decision"] = "stop"
    else:
        summary["decision"] = (
            "promising"
            if summary["empirical"] and summary["excess"] * 100 >= summary["n"] * 15
            else "stop"
        )
    print(summary)
    body = (
        json.dumps(
            dict(
                program_sha256=hashlib.sha256(
                    (ROOT / "thresholds.py").read_bytes()
                ).hexdigest(),
                calibration_per_scenario=N_CAL,
                valid_per_scenario=N_TEST,
                alternatives_per_scenario=N_TEST,
                scenarios=result,
                comparison=summary,
            ),
            sort_keys=True,
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )
    if a.check:
        assert body == OUT.read_text()
    else:
        with OUT.open("x", encoding="utf8", newline="\n") as f:
            f.write(body)


if __name__ == "__main__":
    main()
