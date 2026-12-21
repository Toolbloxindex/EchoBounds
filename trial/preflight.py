"""Network smoke test on one previously opened development example only."""

from common import BEAM, IDS
from cutout import crop, info
from intake import EVENTS, LOG, used, MAX_CUMULATIVE, record_path, sha, summary
from power import Bounded, power_name, select
from anchored import read_clocks
from power import load_power
import json
from datetime import datetime, timezone

if __name__ == "__main__":
    k = "FRB20181231C"
    assert k not in IDS
    a = json.loads(record_path(k).read_bytes())
    client = Bounded()
    client.total = min(2_000_000, client.total)
    if a["bytes"] + used() >= MAX_CUMULATIVE:
        raise RuntimeError("ceiling")
    with LOG.open("a", encoding="utf8") as f:
        f.write(
            json.dumps(
                dict(
                    k=k,
                    bytes=a["bytes"],
                    task="smoke",
                    utc=datetime.now(timezone.utc).isoformat(),
                )
            )
            + "\n"
        )
    with client.s.get(a["source"], stream=True, timeout=(12, 60)) as r:
        r.raise_for_status()
        blob = r.raw.read(a["bytes"])
    assert sha(blob) == a["sha256"]
    z, meta = crop(EVENTS[k], blob)
    assert summary(z) == a["arrays"] and meta == a["metadata"]
    m = info(power_name(k), EVENTS[k], client)
    p = load_power(k)
    frames = read_clocks(k, p)
    lookup = dict(zip(m["id"], m["clocks"]))
    assert [lookup[q] for q in p["line"]] == frames.tolist()
    assert select(m, z, BEAM) == (0, len(m["f"]))
    print(
        k,
        "MATCH: header, ID, clock fields, full interval selection, intensity crop",
        client.bytes,
        len(blob),
    )
