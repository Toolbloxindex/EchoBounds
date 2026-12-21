# An independent training run

The original 140,201-parameter model was trained again with a fresh seed of 880731 on a T4, using 69,120 artificial signals. It took 149.184 seconds for the recorded training run, including deliberate pauses to keep the device cool. The original seed of 372159 remains the primary estimate. No astronomical measurements are needed to reproduce training. [Source](../neural.py) · [Report](../t4/training.json) · [Results](../t4/comparison.json)

On the original eight development bursts, error on matched frequencies was 0.06733. With guard channels and disjoint frequencies it rose to 0.13274. The earlier training run gave 0.06836 and 0.13388. This repetition changes both the seed and device. It cannot separate their effects or provide new independent sources.

## Replay

For scoring with the existing weights use [the development instructions](../FOLLOWUP.md). Retraining is optional. To reproduce the separate training run, copy [neural.py](../neural.py) and [pace.py](pace.py) together into a fresh folder with no `out` subdirectory. Install PyTorch with CUDA support, NumPy and psutil. The device must support the temperature and power queries in `nvidia-smi`. Then run

~~~sh
python -B pace.py
~~~

Compare the generated `out/training.json` and `out/final.npz` with the [saved run](../t4). Device, driver and software differences can affect the weights. The program stops at 74 °C and includes pauses in the training clock.

Two earlier temporary sessions did not produce a usable transfer. In the first the training completed but the client failed to find the runtime file. The second stopped at a transfer preflight. The final session checked a known sample and verified the lengths and digests of the returned weights and report. Every session was shut down. Account and client records are kept separate from the experiment.
