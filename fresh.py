"""Replacement lock following a local tracker schema failure. Disjoint seeds."""

import json, hashlib, argparse
from thresholds import run, compare, ROOT, N_TEST, N_CAL, PUBLIC

OUT = ROOT / "tables/fresh.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    protected = ROOT / "tables/thresholds.plan.lock.json"
    tag = json.loads(protected.read_bytes())
    for name in (
        "fresh.py",
        "thresholds.py",
        "sensitivity.py",
        "cone.py",
        "audit.py",
        "prepare.py",
        "fetch.py",
    ):
        fingerprint = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        assert fingerprint in tag["snapshot"]["command"], name
    scenarios = [(k, v) for k in PUBLIC for v in (False, True)]
    result = dict(run(k, v, j + 20) for j, (k, v) in enumerate(scenarios))
    summary = compare(result)
    summary["n"] = N_TEST * len(scenarios)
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
    txt = (
        json.dumps(
            dict(
                plan_sha256=hashlib.sha256(protected.read_bytes()).hexdigest(),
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
        assert txt == OUT.read_text()
    else:
        with OUT.open("x", encoding="utf8", newline="\n") as f:
            f.write(txt)


if __name__ == "__main__":
    main()
