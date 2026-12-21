"""Two bounded retrieval stages followed by fully offline evaluation."""

import argparse, json
from common import HERE, CACHE, IDS, file, verify, mkdir, sha, persist, meter_total
from forecast import all_before, verify_forecasts
from reveal import all_after, score_all
from summary import report, show
import numpy as np


def normalized(d):
    if isinstance(d, dict):
        return {k: normalized(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [normalized(x) for x in d]
    if isinstance(d, (float, np.floating)):
        return round(float(d), 10)
    if isinstance(d, (bool, np.bool_)):
        return bool(d)
    if isinstance(d, np.integer):
        return int(d)
    return d


def results(check):
    h = verify_forecasts()
    observations = score_all()
    grade = report(observations)
    show(grade)
    package = normalized(dict(outcomes=observations, summary=grade))
    path = HERE / "scores.json"
    if check:
        saved = json.loads(path.read_bytes())
        assert saved == package
        print("MATCH", sha(path.read_bytes()))
    else:
        persist(path, package)
        meta = {}
        for k in IDS:
            doc = json.loads(file(k, "forecast.json").read_bytes())
            m = dict(forecast=doc)
            if doc["ok"]:
                m["measurement"] = json.loads(file(k, "outcome.json").read_bytes())
            meta[k] = m
        persist(
            HERE / "receipts.json",
            dict(
                archive=meta,
                forecast_lock=json.loads((CACHE / "predictions.json").read_bytes()),
                lock_hash=h,
                traffic=meter_total(),
            ),
        )
        print("recorded scores", sha(path.read_bytes()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=("forecast", "measure", "record", "check", "integrity")
    )
    a = parser.parse_args()
    verify()
    if a.stage == "integrity":
        print("PROTOCOL matches all code, weights and source assignments")
        return
    mkdir()
    if a.stage == "forecast":
        all_before()
    elif a.stage == "measure":
        all_after()
    else:
        results(a.stage == "check")


if __name__ == "__main__":
    main()
