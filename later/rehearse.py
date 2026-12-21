"""Rehearse the prospective grading procedure with the previous cohort only."""

from inputs import PROJECT, np, json
from common import IDS, file, unpack
from decision import summarize, show
from feature import network, rank
from rivals import more
import copy


def main():
    old = json.loads((PROJECT / "trial/scores.json").read_bytes())["outcomes"]
    r = json.loads((PROJECT / "triage/rivals.json").read_bytes())
    ranks = r["ranks"]
    assert set(ranks) == set(IDS) == set(old)
    model = network()
    for k in IDS:
        meta = json.loads(file(k, "coarse.json").read_bytes())
        z = unpack(file(k, "coarse.npz"), meta["arrays"])
        raw = rank(z, meta["params"], model)
        assert more(z, raw) == ranks[k]
    q = summarize(old, ranks)
    show(q)
    for name, target in [("eligible", "main"), ("sensitivity", "low")]:
        v = q[name]
        p = r[target]
        assert v["n"] == p["n"] and v["decision"] == "pass"
        assert v["best"] == p["best"] and np.isclose(v["margin"], p["delta"], atol=1e-8)
        for key, row in v["methods"].items():
            previous = p["methods"][key]
            assert row["top"] == previous["names"]
            assert np.isclose(row["rho"], previous["spearman"], atol=1e-8)
    test = copy.deepcopy(ranks)
    for k in test:
        test[k]["weighted"] *= -1
    assert summarize(old, test)["eligible"]["decision"] == "fail"
    print("Verified prior scores, all intensity-only ranks, decision and sign reversal")


if __name__ == "__main__":
    main()
