"""Score the independent synthetic seed. The first model stays primary."""

from neural import np, torch, prepare, load_net, HERE
from predict import coverage, collapse
from parameters import KEYS
from intake import read, record_path
from power import load_power
from anchored import read_clocks, physical_reference, aligned_loss
from separation import parts, fft_score
import json, argparse


@torch.inference_mode()
def net_curves(net, z, centers):
    row = collapse(z, coverage(z, np.sort(centers)))
    x = torch.from_numpy(row[0][None, :]).float()
    s = torch.tensor([row[2]["smear"]], dtype=torch.float32)
    flag = torch.zeros(1, dtype=torch.bool)
    return dict(
        repeat=net(x, s, flag)[0].numpy().astype(float),
        repeat_blind=net(x, s, ~flag)[0].numpy().astype(float),
    )


def run():
    old = json.loads((HERE / "separation.json").read_bytes())["events"]
    prepare()
    net = load_net(HERE / "t4")
    report = {}
    for k in KEYS:
        z = read(k)
        p = load_power(k)
        fpga = read_clocks(k, p)
        meta = json.loads(record_path(k).read_bytes())["metadata"]
        rows = {}
        for tag, (a, b) in parts(p["line"]).items():
            predictions = net_curves(net, z, p["f"][a])
            y, v, info = physical_reference(p, fpga, z, meta, b)
            loss = aligned_loss(y, v, predictions)
            score = fft_score(y, v, predictions)
            source = old[k][tag]
            for m in [
                "timed",
                "blind",
                "tail_phase",
                "classical_pair",
                "spectrum_scaled",
            ]:
                loss[m] = source["loss"][m]
                score[m] = source["fft"][m]
            rows[tag] = dict(loss=loss, score=score)
        report[k] = rows
    totals = {}
    for case, groups in [("full", ["all"]), ("apart", ["A", "B"])]:
        losses = {}
        above = {}
        for m in report[KEYS[0]]["all"]["loss"]:
            losses[m] = float(
                np.mean([r[t]["loss"][m] for r in report.values() for t in groups])
            )
            above[m] = float(
                np.mean(
                    [r[t]["score"][m]["above"] for r in report.values() for t in groups]
                )
            )
        totals[case] = dict(loss=losses, above=above)
        print(case, "error", [(k, round(v, 5)) for k, v in losses.items()])
        print(case, "Fourier", [(k, round(v, 5)) for k, v in above.items()])
    return dict(cases=report, means=totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    file = HERE / "t4/comparison.json"
    body = json.dumps(run(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.check:
        assert body == file.read_text()
    else:
        with file.open("x", encoding="utf8", newline="\n") as f:
            f.write(body)
