"""Final reconciliation only. Does not build the independent numerical results."""

import json, sys
from pathlib import Path
import numpy as np
from inference import BLIND, AWARE


def compare(root):
    official = json.loads((root / "trial/scores.json").read_text())
    own = json.loads(Path("derived.json").read_text())
    assert set(own) == set(official["outcomes"])
    checks = []

    def same(a, b):
        checks.extend(abs(np.asarray(a) - np.asarray(b)).flatten().tolist())

    for name, q in own.items():
        p = official["outcomes"][name]
        if "failed" in q:
            assert p["status"] == q["failed"]
            continue
        assert (p["status"] == "ok") == q["all"]["eligible"]
        for k, r in p["scores"].items():
            v = q[k]
            assert ("failed" not in r) == v["eligible"]
            if "failed" in r:
                continue
            for key in ["loss", "sharp", "broad"]:
                for method, value in r[key].items():
                    same(value, v[key][method])
            for method, d in r["fft"].items():
                for key, value in d.items():
                    same(value, v[key][method])
            for key in [
                "correct",
                "shuffled",
                "delayed",
                "reversed",
                "excess",
                "control",
            ]:
                same(r["alias"][key], v["alias"][key])
    ok = {k: r for k, r in own.items() if "all" in r and r["all"]["eligible"]}
    for panel, tags in [("full", ["all"]), ("apart", ["A", "B"])]:
        ref = official["summary"][panel]
        assert list(ok) == ref["events"] == ref["alias"]["events"]
        n = len(ok)
        draws = np.random.default_rng(952719).integers(n, size=(20000, n))
        counts = np.array([np.bincount(a, minlength=n) for a in draws]) / n
        three = lambda x: np.percentile(x, [2.5, 50, 97.5])
        x = lambda key, m: np.array(
            [[v[t][key][m] for t in tags] for v in ok.values()]
        ).mean(axis=1)
        t, b = x("loss", "timed"), x("loss", "blind")
        loss = ref["loss"]["timed_vs"]["blind"]
        skill = ref["above"]["timed_vs"]["blind"]
        alias = ref["alias"]["contrast"]
        same(three(1 - counts @ t / (counts @ b)), loss["relative_boot"])
        for z, r in [
            (b - t, loss),
            (x("above", "timed") - x("above", "blind"), skill),
            (x("alias", "correct") - x("alias", "shuffled"), alias),
        ]:
            if r is alias:
                indices = np.random.default_rng(9929).integers(n, size=(20000, n))
                same(three(z[indices].mean(axis=1)), r["bootstrap"])
            else:
                same(three(counts @ z), r["bootstrap"])
            same(sum(z > 0), r["wins"])
            same(sum(z == 0), r["ties"])
        for key, pool in [("blind", BLIND), ("conventional", AWARE)]:
            refpool = ref["loss"][key]
            a = np.stack([x("loss", j) for j in pool], axis=1)
            assert pool[a.mean(axis=0).argmin()] == refpool["best"]
            same(
                three(1 - counts @ t / ((counts @ a).min(axis=1))), refpool["reselect"]
            )
    result = dict(count=len(checks), max_abs=max(checks))
    print(result)
    assert max(checks) < 1e-9
    return result


if __name__ == "__main__":
    Path("compare.json").write_text(
        json.dumps(compare(Path(sys.argv[1])), indent=2) + "\n"
    )
