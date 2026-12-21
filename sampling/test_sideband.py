import json, numpy as np
from anchored import physical_reference, read_clocks, parametric
from intake import read, record_path, CACHE, HERE
from parameters import KEYS as DIRECT
from power import load_power
from predict import coverage
from separation import parts
from sideband import alias_design, alias_score


def run(k):
    z = read(k)
    p = load_power(k)
    frame = read_clocks(k, p)
    meta = json.loads(record_path(k).read_bytes())["metadata"]
    par = json.loads((CACHE / "parameters" / (k + ".json")).read_bytes())["model"]
    rows = {}
    for tag, (a, b) in parts(p["line"]).items():
        mask = coverage(z, np.sort(p["f"][a]))
        pred = parametric(z, par, mask)["spectrum_scaled"]
        coef = alias_design(z, mask)
        y, ok, d = physical_reference(p, frame, z, meta, b)
        rows[tag] = alias_score(coef, y, ok, pred)
    print(
        k,
        [
            round(rows["all"][m], 3)
            for m in ["correct", "shuffled", "excess", "control"]
        ],
    )
    return rows


if __name__ == "__main__":
    rows = {k: run(k) for k in DIRECT}
    for tags in [("all",), ("A", "B")]:
        for m in [
            "correct",
            "shuffled",
            "reversed",
            "delayed",
            "excess",
            "control",
            "direction",
        ]:
            scores = np.array([np.mean([r[t][m] for t in tags]) for r in rows.values()])
            print(tags, m, round(scores.mean(), 4), int(sum(scores > 0)))
    path = HERE / "sideband.json"
    payload = json.dumps(rows, sort_keys=True, allow_nan=False, indent=2) + "\n"
    if path.exists():
        assert path.read_text() == payload
    else:
        with path.open("x", encoding="utf8", newline="\n") as f:
            f.write(payload)
