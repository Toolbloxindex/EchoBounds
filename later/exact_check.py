"""Exercise the exact transport with development metadata only and no power bytes."""

from inputs import PROJECT, info, verify, np, json
from common import IDS, file


class Cached:
    def __init__(self, k, beam):
        folder = PROJECT / "cache/erasure"
        self.blocks = {
            tuple(map(int, p.stem.split(".")[1:])): p.read_bytes()
            for p in folder.glob(k + ".*.bin")
        }
        self.size = beam["file_bytes"]
        self.name = beam["name"]
        self.bytes = 0

    def read(self, name, left, right):
        assert name == self.name
        n = right + 1 - left
        payload = bytearray(n)
        self.bytes += n
        need = n
        for (i, j), buf in self.blocks.items():
            a, b = max(i, left), min(j, right + 1)
            if a < b:
                payload[a - left : b - left] = buf[a - i : b - i]
                need -= b - a
        assert need == 0
        return self.size, bytes(payload)


def main():
    verify()
    totals = []
    for k, i in IDS.items():
        doc = json.loads(file(k, "beam.json").read_bytes())
        m = Cached(k, doc)
        rebuilt, ranges = info(doc["name"], i, m)
        assert rebuilt == {k: v for k, v in doc.items() if k not in ("lo", "hi")}
        totals.append((len(ranges), m.bytes))
    print(
        len(totals),
        "intact inventories. Range count and payload",
        np.min(totals, 0),
        np.max(totals, 0),
    )


if __name__ == "__main__":
    main()
