"""Read only identifiers and repeater links. Ignore labels and waveforms."""

from pathlib import Path
import csv, io, json, hashlib, requests

HERE = Path(__file__).resolve().parent
CAT1 = "https://assets.chime-frb.ca/catalogs/basecat1/releases/2024v1/data/basecat1_catalog.json"
CAT2 = "https://assets.chime-frb.ca/catalogs/catalog2/releases/20251231/data/chimefrbcat2.csv"


def fetch(url, cap):
    with requests.get(url, timeout=(15, 35), stream=True) as response:
        response.raise_for_status()
        data = bytearray()
        for b in response.iter_content(65536):
            if len(data) + len(b) > cap:
                raise ValueError("size")
            data.extend(b)
    return bytes(data)


def ids():
    ca = fetch(CAT1, 1_000_000)
    cb = fetch(CAT2, 15_000_000)
    h = [hashlib.sha256(v).hexdigest() for v in (ca, cb)]
    assert h[0] == "499b5f13e6fd1ece31e67c21c12b54c5ef4eab7b5b3c0db2a48c7ca8cd91c9e4"
    names = sorted({d["tns_name"] for d in json.loads(ca)})
    assert len(names) == 140 and names[34] == "FRB20190124F"
    rows = {}
    for d in csv.DictReader(io.StringIO(cb.decode("utf-8-sig"))):
        n = d["tns_name"]
        if n not in names:
            continue
        obs = dict(
            name=n, event_id=int(d["event_id"]), group=d["repeater_name"].strip()
        )
        if n in rows and obs != rows[n]:
            raise ValueError("identity conflict")
        rows[n] = obs
    print("matched", len(rows), "unmatched", [k for k in names if k not in rows])
    print("groups", sorted({v["group"] for v in rows.values()}))
    return dict(
        sha256=h,
        bytes=[len(ca), len(cb)],
        names=[rows.get(n, dict(name=n)) for n in names],
    )


if __name__ == "__main__":
    data = ids()
    p = HERE / "identity.json"
    if p.exists():
        assert data == json.loads(p.read_bytes())
    else:
        with p.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.write("\n")
    print(data["bytes"], data["sha256"])
