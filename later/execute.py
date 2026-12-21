"""Implement three consecutive locks. Use one process at a time."""

from inputs import (
    ROOT,
    CACHE,
    LATER,
    MANIFEST,
    confirm,
    current,
    sha,
    load,
    file,
    persist,
    stamp,
    pack,
    unpack,
    Fetch,
    seal,
    commitment,
    intensity,
    band,
    slice_power,
    used,
    Declined,
    Absent,
    np,
    json,
)
from forecast import design
from reveal import reduce, compare
from feature import network, rank
from rivals import more
from decision import show, summarize
import argparse, requests


def normalized(d):
    if isinstance(d, dict):
        return {k: normalized(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [normalized(v) for v in d]
    if isinstance(d, (float, np.floating)):
        return round(float(d), 10)
    if isinstance(d, (bool, np.bool_)):
        return bool(d)
    if isinstance(d, np.integer):
        return int(d)
    return d


def priority(k, session, net):
    p = file(k, "priority.json")
    if p.exists():
        return load(k, "priority")
    try:
        meta = intensity(k, session)
        z = unpack(file(k, "input.npz"), meta["arrays"])
        raw = rank(z, meta["params"], net)
        scores = more(z, raw)
        out = dict(
            name=k,
            ok=True,
            source=meta["source"],
            size=meta["bytes"],
            coarse=meta["arrays"],
            ranks=scores,
        )
    except (Declined, Absent) as e:
        out = dict(name=k, ok=False, reason=str(e))
    except ValueError as e:
        if str(e) != "inadequate sampling":
            raise
        out = dict(name=k, ok=False, reason=str(e))
    out["utc"] = stamp()
    persist(p, out)
    return out


def predict(k, client, prior):
    p = file(k, "predicted.json")
    if p.exists():
        r = load(k, "predicted")
        assert r["prior"] == prior
        return r
    a = load(k, "priority")
    try:
        if not a["ok"]:
            raise Declined(a["reason"])
        doc = load(k, "input")
        z = unpack(file(k, "input.npz"), a["coarse"])
        v = band(k, z, client)
        lo, hi = v["lo"], v["hi"]
        g, arr = design(
            z, doc["params"], np.array(v["f"][lo:hi]), np.array(v["id"][lo:hi])
        )
        assert not file(k, "outcome.json").exists()
        out = dict(
            name=k,
            ok=True,
            prior=prior,
            group=[lo, hi],
            clock=v["digest_clock"],
            frequencies=v["digest_freq"],
            meta=sha(file(k, "band.json").read_bytes()),
            ranges=v["regions"],
            protected=[v["begin"], v["begin"] + v["nt"] * 8 * v["rows"]],
            diagnostics=g,
            predictions=pack(file(k, "predicted.npz"), arr),
        )
    except (Declined, Absent) as e:
        out = dict(name=k, ok=False, prior=prior, reason=str(e))
    out["utc"] = stamp()
    persist(p, out)
    return out


def outcome(k, client, prior):
    path = file(k, "outcome.json")
    if path.exists():
        o = load(k, "outcome")
        assert o["prior"] == prior
        return o
    a = load(k, "predicted")
    try:
        if not a["ok"]:
            raise Declined(a["reason"])
        assert a["meta"] == sha(file(k, "band.json").read_bytes())
        v = load(k, "band")
        m = load(k, "input")
        z = unpack(file(k, "input.npz"), load(k, "priority")["coarse"])
        entered = stamp()
        signal, frame, rec = slice_power(k, v, client)
        stats, actual = reduce(signal, frame, z, m["obs"])
        o = dict(
            name=k,
            ok=True,
            prior=prior,
            start=entered,
            input=rec,
            stats=stats,
            arrays=pack(file(k, "outcome.npz"), actual),
        )
    except (Declined, Absent) as e:
        o = dict(name=k, ok=False, prior=prior, reason=str(e))
    o["utc"] = stamp()
    persist(path, o)
    return o


def one(k):
    c = load(k, "predicted")
    b = load(k, "outcome")
    if not b["ok"]:
        return dict(status=b["reason"])
    cube = unpack(file(k, "predicted.npz"), c["predictions"])
    signal = unpack(file(k, "outcome.npz"), b["arrays"])
    scores = compare(cube, signal, b["stats"], c["diagnostics"])
    return dict(
        status=scores["all"].get("failed", "ok"), scores=scores, diagnostic=b["stats"]
    )


def clocks():
    hashes = {
        phase: commitment(phase) for phase in ("priority", "predicted", "outcome")
    }
    logs = {
        phase: json.loads((CACHE / (phase + ".lock.json")).read_bytes())
        for phase in hashes
    }
    assert logs["priority"]["utc"] <= logs["predicted"]["utc"] <= logs["outcome"]["utc"]
    rows = {k: {p: load(k, p) for p in hashes} for k in LATER}
    for v in rows.values():
        assert (
            v["predicted"]["prior"] == hashes["priority"]
            and v["outcome"]["prior"] == hashes["predicted"]
        )
        for p in hashes:
            assert v[p]["utc"] <= logs[p]["utc"]
    for line in (CACHE / "traffic.jsonl").read_text().splitlines():
        v = json.loads(line)
        if v["kind"] == "intensity":
            assert v["utc"] <= logs["priority"]["utc"]
        if v["kind"] == "metadata":
            assert logs["priority"]["utc"] <= v["utc"] <= logs["predicted"]["utc"]
            d = rows[v["k"]]["predicted"]
            if d["ok"]:
                first, last = d["protected"]
                assert v["lo"] + v["bytes"] <= first or v["lo"] >= last
        if v["kind"] == "power":
            assert v["utc"] >= logs["predicted"]["utc"]
    return dict(hashes=hashes, locks=logs, events=rows, bytes=used())


def analyze(check):
    receipts = clocks()
    ranks = {
        k: v["priority"]["ranks"]
        for k, v in receipts["events"].items()
        if v["priority"]["ok"]
    }
    scores = {k: one(k) for k in LATER}
    result = summarize(scores, ranks)
    show(result)
    package = normalized(dict(results=result, outcomes=scores))
    out = ROOT / "scores.json"
    if check:
        assert json.loads(out.read_bytes()) == package
    else:
        persist(out, package)
        persist(ROOT / "receipts.json", receipts)
    print("Scores", sha(out.read_bytes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "freeze",
            "verify",
            "priority",
            "predicted",
            "outcome",
            "record",
            "check",
        ],
    )
    a = parser.parse_args().stage
    if a == "freeze":
        persist(MANIFEST, current())
        print(sha(MANIFEST.read_bytes()))
        return
    confirm()
    print("Protocol", sha(MANIFEST.read_bytes()))
    if a == "verify":
        return
    if a in ("record", "check"):
        analyze(a == "check")
        return
    if a == "priority":
        net = network()
        session = requests.Session()
        session.headers.update({"Accept-Encoding": "identity"})
    else:
        prior = commitment("priority" if a == "predicted" else "predicted")
        client = Fetch("metadata" if a == "predicted" else "power")
    for i, k in enumerate(LATER):
        if a == "priority":
            q = priority(k, session, net)
        elif a == "predicted":
            q = predict(k, client, prior)
        else:
            q = outcome(k, client, prior)
        print(a, i + 1, k, q.get("reason", "ok"), used(), flush=True)
    print(a, seal(a))


if __name__ == "__main__":
    main()
