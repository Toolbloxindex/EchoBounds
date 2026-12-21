"""Extract coarse parametric fits to test the strongest catalog baseline."""

from io import BytesIO
from datetime import datetime, timezone
import json
import h5py
import requests
from intake import HERE, CACHE, LOG, used, MAX_CUMULATIVE, MAX_SINGLE, sha, record_path

KEYS = (
    "FRB20181231C",
    "FRB20190102A",
    "FRB20190106B",
    "FRB20181221A",
    "FRB20190110A",
    "FRB20181221B",
    "FRB20181220A",
    "FRB20181209A",
)


def params(raw):
    with h5py.File(BytesIO(raw), "r") as f:
        v = json.loads(f.attrs["burst_parameters_json"])
        return dict(
            model=v,
            attrs={
                k: str(x)
                for k, x in f.attrs.items()
                if any(
                    w in k
                    for w in (
                        "scatt",
                        "spectral",
                        "res_",
                        "dm_",
                        "exp",
                        "ref_freq",
                        "freq_factor",
                        "time_factor",
                        "upsample",
                    )
                )
            },
        )


def collect(k, s):
    if k not in KEYS:
        raise KeyError(k)
    d = CACHE / "parameters"
    d.mkdir(exist_ok=True)
    file = d / (k + ".json")
    receipt = json.loads(record_path(k).read_bytes())
    if file.exists():
        rec = json.loads(file.read_bytes())
        assert rec["sha256"] == receipt["sha256"]
        return rec
    n = receipt["bytes"]
    if n > min(MAX_CUMULATIVE - used(), MAX_SINGLE):
        raise ValueError("coarse cap reached")
    with LOG.open("a", encoding="utf8") as f:
        f.write(
            json.dumps(
                dict(
                    k=k,
                    bytes=n,
                    utc=datetime.now(timezone.utc).isoformat(),
                    task="parameters",
                )
            )
            + "\n"
        )
    with s.get(receipt["source"], stream=True, timeout=(15, 80)) as res:
        res.raise_for_status()
        assert res.status_code == 200
        data = res.raw.read(n)
    assert len(data) == n and sha(data) == receipt["sha256"]
    rec = dict(**params(data), sha256=sha(data))
    file.write_text(json.dumps(rec, sort_keys=True, allow_nan=False), encoding="utf8")
    return rec


if __name__ == "__main__":
    with requests.Session() as s:
        for name in KEYS:
            p = collect(name, s)
            print(name, used(), list(p["model"]), flush=True)
