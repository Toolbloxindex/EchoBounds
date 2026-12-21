"""Report both sets after a missing coverage in an already failed split. See REPAIR.md."""

import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "later"))
from copy import deepcopy
from execute import ROOT, confirm, clocks, LATER, one, normalized, sha, persist, json
from decision import report, show, summarize


def protected(records, ranks):
    # The locked primary does not include a failed split.
    primary = report(records)
    data = deepcopy(records)
    failures = []
    for k, r in data.items():
        if r["status"] not in ("ok", "reference SNR below eight"):
            continue
        for g in ("A", "B"):
            d = r["diagnostic"][g]
            if "whole" in d:
                continue
            # This placeholder only short-circuits the failed-split predicate.
            # Nothing from it is reported. The export retains the originals.
            assert d == r["scores"][g] == dict(failed="few channels")
            failures.append([k, g])
            d["whole"] = 0.0
    assert failures == [["FRB20190617B", "B"]]
    result = summarize(data, ranks)
    assert primary == result["timing"]
    eligible = primary["apart"]["alias"]["events"]
    assert result["eligible"]["events"] == eligible
    for k, _ in failures:
        assert k not in result["marks"]
    expanded = [
        k
        for k, r in records.items()
        if r["status"] in ("ok", "reference SNR below eight")
        and all(
            "failed" not in r["scores"][g]
            and "correct" in r["scores"][g]["alias"]
            and r["diagnostic"][g]["whole"] >= 0.90
            for g in ["A", "B"]
        )
    ]
    assert result["sensitivity"]["events"] == expanded
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["record", "check"])
    mode = parser.parse_args().stage
    confirm()
    receipts = clocks()
    ranks = {
        k: v["priority"]["ranks"]
        for k, v in receipts["events"].items()
        if v["priority"]["ok"]
    }
    scores = {k: one(k) for k in LATER}
    result = protected(scores, ranks)
    show(result)
    package = normalized(dict(results=result, outcomes=scores))
    out = ROOT / "scores.json"
    if mode == "record":
        assert not out.exists() and not (ROOT / "receipts.json").exists()
        persist(out, package)
        persist(ROOT / "receipts.json", receipts)
    assert json.loads(out.read_bytes()) == package
    print("Scores", sha(out.read_bytes()))


if __name__ == "__main__":
    main()
