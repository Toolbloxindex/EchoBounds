"""Independent simulation seed. Cloud compute accounting is kept by the caller."""

import json, time
from pathlib import Path
import neural
from torch.optim.optimizer import register_optimizer_step_post_hook

out = Path("out")
out.mkdir()
seed = 880731
state = {"steps": 0, "pause": 0.04}


def pace(optimizer, args, kwargs):
    state["steps"] += 1
    i = state["steps"]
    if i % 16 == 0:
        neural.torch.cuda.synchronize()
        temp = neural.health()["temperature"]
        if temp >= 74:
            raise RuntimeError("resource stop")
        state["pause"] = (
            0.030
            if temp < 58
            else 0.056
            if temp < 64
            else 0.13
            if temp < 68
            else 0.275
            if temp < 71
            else 0.46
        )
        if temp >= 70:
            time.sleep(min(16.0, 2.0 * (temp - 68)))
        if i % 64 == 0:
            print(f"CP {i} C {temp:.1f}", flush=True)
    time.sleep(state["pause"])


handle = register_optimizer_step_post_hook(pace)
try:
    neural.train(1440, "cuda", seed, 1270, out)
    (out / "weights.npz").rename(out / "final.npz")
    meta = json.loads((out / "training.json").read_bytes())
    meta["program"] = {"neural.py": meta["program"]}
    meta["colab"] = "See separate runtime receipt"
    meta["paced"] = True
    (out / "training.json").write_text(
        json.dumps(meta, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
finally:
    handle.remove()
if state["steps"] != meta["steps"]:
    raise ValueError("incomplete training")
print(
    f"Training complete {meta['weights']} {meta['points'][-1]['wall']:.3f}", flush=True
)
