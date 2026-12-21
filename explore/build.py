"""Build the single-file viewer offline from the locked aggregate records."""

from pathlib import Path
import json, hashlib, argparse

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
OUT = PROJECT / "EchoBounds.html"


def read(f):
    return json.loads((PROJECT / f).read_bytes())


def make():
    d = read("explore/residual.json")
    cohorts = {}
    for part in ("trial", "later"):
        data = read(part + "/scores.json")
        s = data["summary"] if part == "trial" else data["results"]["timing"]
        config = {}
        events = {}
        for view in ("full", "apart"):
            z = s[view]
            sides = ["all"] if view == "full" else ["A", "B"]
            head = z["loss"]
            w = head["timed_vs"]["blind"]
            c = head["conventional"]
            config[view] = dict(
                n=z["n"],
                effect=w["relative"],
                range=w["relative_boot"],
                winner=c["best"],
                other=c["gain"],
                interval=c["reselect"],
                contrast=z["alias"]["contrast"]["mean"],
                noise=z["alias"]["contrast"]["bootstrap"],
            )
            for k, t in data["outcomes"].items():
                row = events.setdefault(k, dict(name=k, state=t["status"]))
                if k not in z["events"]:
                    if t["status"] == "ok":
                        row["reason"] = next(
                            (
                                v["failed"]
                                for v in t["scores"].values()
                                if "failed" in v
                            ),
                            "split unavailable",
                        )
                    continue
                groups = [t["scores"][g] for g in sides]

                def mean(fn):
                    return sum(fn(x) for x in groups) / len(groups)

                names = ["timed", "blind", c["best"]]
                loss = [mean(lambda x: x["loss"][u]) for u in names]
                profiles = [d[k][view][m] for m in names]
                assert all(
                    abs(x - sum(p)) < 2.0e-8 and len(p) == 32
                    for x, p in zip(loss, profiles)
                )
                row[view] = dict(
                    loss=loss,
                    profiles=profiles,
                    signal=t["diagnostic"]["all"]["snr"],
                    true=mean(lambda x: x["alias"]["correct"]),
                    null=mean(lambda x: x["alias"]["shuffled"]),
                    delta=mean(
                        lambda x: (
                            x["fft"]["timed"]["above"] - x["fft"]["blind"]["above"]
                        )
                    ),
                )
            assert sum(view in r for r in events.values()) == z["n"]
        cohorts[part] = dict(config=config, events=list(events.values()))
    later = read("later/scores.json")["results"]
    receipts = read("later/receipts.json")["events"]
    eligible = later["eligible"]
    assert eligible["decision"] == "fail" and eligible["best"] == "broad_snr"
    ranks = {}
    for method in ("weighted", "broad_snr"):
        order = sorted(
            eligible["events"],
            key=lambda name: -receipts[name]["priority"]["ranks"][method],
        )
        table = eligible["methods"][method]
        assert order[: len(order) // 3] == table["top"]
        ranks[method] = dict(
            names=order,
            mean=table["selected"]["correct"],
            rest=table["rest"],
            rho=table["rho"],
            range=table["gap_boot"],
        )
    return dict(blocks=cohorts, ranks=ranks)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    arg = p.parse_args()
    d = json.dumps(make(), separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    t = (HERE / "page.html").read_text("utf8")
    assert t.count("$$DATA$$") == 1 and t.count("$$APP$$") == 1
    data = (
        t.replace("$$DATA$$", d)
        .replace("$$APP$$", (HERE / "app.js").read_text("utf8"))
        .encode("utf-8")
    )
    if not arg.check:
        OUT.write_bytes(data)
    assert OUT.read_bytes() == data
    print(len(data), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
