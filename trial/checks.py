"""Reference-only and eight-development-case checks. Do not fetch any trial event."""

from common import IDS, NAMES, METHODS, AWARE, BLIND
from parameters import KEYS
from intake import read, record_path, CACHE, HERE
from power import load_power
from sideband import synthetic
from anchored import read_clocks
from forecast import design
from reveal import reduce, compare
from summary import report
import json, copy


def validate_lock():
    for k in ("neural.py", "predict.py", "study.py"):
        assert (HERE / k).is_file()
    assert not set(KEYS) & set(IDS)
    assert not set(AWARE) & set(BLIND)
    assert len(set(METHODS)) == len(METHODS) == 29
    assert {r["name"] for r in NAMES[:35]} >= set(KEYS)
    assert [r["name"] for r in NAMES[35:] if not r["group"]][:60] == list(IDS)
    assert all(r["name"] not in IDS for r in NAMES if r["group"])


def exercise():
    old = json.loads((HERE / "separation.json").read_bytes())
    rows = {}
    for k in KEYS:
        z = read(k)
        p = load_power(k)
        fpga = read_clocks(k, p)
        meta = json.loads(record_path(k).read_bytes())["metadata"]
        par = json.loads((CACHE / "parameters" / (k + ".json")).read_bytes())["model"]
        design_info, curves = design(z, par, p["f"], p["line"])
        assertions = 0
        stats, actual = reduce(p, fpga, z, meta)
        entries = compare(curves, actual, stats, design_info)
        for tag in ("all", "A", "B"):
            assert "failed" not in entries[tag]
            for m in METHODS:
                assert (
                    abs(old["events"][k][tag]["loss"][m] - entries[tag]["loss"][m])
                    < 2.0e-8
                )
                for field in ("above", "nearby", "far"):
                    assert (
                        abs(
                            old["events"][k][tag]["fft"][m][field]
                            - entries[tag]["fft"][m][field]
                        )
                        < 2.0e-8
                    )
                    assertions += 1
                assertions += 1
        print(k, "checked", assertions)
        rows[k] = dict(status="ok", scores=entries, diagnostic=stats)
    tested = report(rows)
    assert tested["decision"] == dict(machine="insufficient", timing="insufficient")
    assert abs(tested["full"]["loss"]["mean"]["timed"] - 0.06836) < 1.0e-5
    assert abs(tested["apart"]["loss"]["mean"]["timed"] - 0.13388) < 1.0e-5
    assert abs(tested["apart"]["alias"]["correct"]["mean"] - 0.2195) < 0.0001
    print("eight development cases match")
    return rows


def positive_control(rows):
    # Rule-level checks. These are deterministic fabricated values.
    clones = {f"u{k}": copy.deepcopy(rows[KEYS[k % 8]]) for k in range(40)}
    for r in clones.values():
        for tag, group in r["scores"].items():
            for m in METHODS:
                group["loss"][m] = 0.01 if m == "timed" else 0.5
                group["fft"][m]["above"] = 0.27 if m == "timed" else 0.10
            group["alias"].update(
                correct=0.3, shuffled=0.01, delayed=0.01, reversed=0.02
            )
    trial = report(clones)
    assert trial["decision"]["machine"] == trial["decision"]["timing"] == "pass"
    for r in clones.values():
        for group in r["scores"].values():
            group["loss"]["timed"] = 0.51
            group["alias"]["correct"] = -0.1
    trial = report(clones)
    assert trial["decision"]["machine"] == trial["decision"]["timing"] == "fail"
    print("both decision controls pass")


if __name__ == "__main__":
    validate_lock()
    synthetic()
    positive_control(exercise())
