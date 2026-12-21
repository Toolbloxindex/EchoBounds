"""Fetch only the published tables, numeric inputs, and source as inert text for comparison."""

from pathlib import Path
import hashlib, json
import numpy as np
import requests

ROOT = Path(__file__).resolve().parent
CACHE = ROOT.parent / "cache" / "cadence"
REPO = "Huan-Zhou-spec/Microlensing-FRBs"
REV = "0d16865d3a891c1434dd5db8a6c2300077a894e4"
PINS = {
    "FRB_data/CHIME_cat2_frb/chimefrbcat2_unique_first_repeaters.npy": [
        "09a26798193e6b1e64d1d45f0423b63532fb70d0",
        397216,
    ],
    "FRB_data/CHIME_cat2_frb/chimefrbcat2_unique_non_repeater.npy": [
        "fba8fa16f429666a4f30c51c44ec71ad4cc51558",
        16966016,
    ],
    "SearchLensedFRB.py": ["491c59669e3bcffb3197c995f2c50959877e702f", 21162],
    "fpbh.py": ["eb9d507852c2dc117c55183460af78d05d5693aa", 7356],
    "fpbh_bound/FRB_fpbh_vs_ML.txt": ["c2b02065174fd7df8c45c5417562d1e8dcd0eba2", 2519],
    "fpbh_bound/fpbh.pdf": ["82150e0db5019250c6e90c0be595d0293a2596fa", 29933],
    "modules/analysis_data.py": ["bdea0b7b4d4bfc913853b51baabf24c7d233bf3b", 42524],
    "modules/fpbh_data.py": ["7b31d155fcd39c1ac57ed5a746c2a3f72a589194", 4645],
}
LIMIT = 140_000_000


def local(name):
    if name not in PINS:
        raise KeyError(name)
    return CACHE / (name.rsplit("/", 1)[-1] + (".txt" if name.endswith(".py") else ""))


def verify(name, b):
    blob, size = PINS[name]
    if (
        len(b) != size
        or hashlib.sha1(b"blob " + str(size).encode() + b"\x00" + b).hexdigest() != blob
    ):
        raise ValueError(f"Original blob differs at {name}")
    return {"size": size, "sha256": hashlib.sha256(b).hexdigest()}


def load(kind):
    name = "FRB_data/CHIME_cat2_frb/chimefrbcat2_unique_" + kind + ".npy"
    p = local(name)
    verify(name, p.read_bytes())
    # No object arrays, arbitrary code execution or dynamic imports.
    data = np.load(p, allow_pickle=False, max_header_size=10000)
    assert data.ndim == 1 and not data.dtype.hasobject
    return data


def main():
    if not __debug__:
        raise SystemExit("use assertions")
    CACHE.mkdir(exist_ok=True, parents=True)
    total = 0
    info = {}
    for name in PINS:
        path = local(name)
        if not path.exists():
            u = "https://raw.githubusercontent.com/" + REPO + "/" + REV + "/" + name
            with requests.get(u, stream=True, timeout=(15, 60)) as r:
                print(name, r.status_code, flush=True)
                r.raise_for_status()
                if r.status_code != 200:
                    raise ValueError("Incomplete HTTP object")
                raw = bytearray()
                for chunk in r.iter_content(65536):
                    total += len(chunk)
                    if total > LIMIT or len(raw) + len(chunk) > PINS[name][1]:
                        raise ValueError("body too large")
                    raw.extend(chunk)
                verify(name, raw)
                with path.open("xb") as f:
                    f.write(raw)
        info[name] = verify(name, path.read_bytes())
        print(name, info[name], flush=True)
    rec = (
        json.dumps(dict(repo=REPO, revision=REV, files=info), indent=2, sort_keys=True)
        + "\n"
    ).encode()
    report = ROOT / "inputs.json"
    if report.exists():
        if report.read_bytes() != rec:
            raise ValueError("registered files changed")
    else:
        with report.open("xb") as f:
            f.write(rec)
    print("New bytes", total)
    for kind in ("first_repeaters", "non_repeater"):
        x = load(kind)
        print(kind, len(x), x.dtype.names)


if __name__ == "__main__":
    main()
