# A pulse between the samples

The central comparison uses the same burst in ordinary CHIME intensity and high-time-resolution beamformed power. The coarse sampling period is 983.04 microseconds. The neural estimate is sampled every 61.44 microseconds. The power reference uses averages of twelve native frames, or 30.72 microseconds. We score both after smoothing with a Gaussian of standard deviation 100 microseconds.

The network takes the light measured in each time bin, separated into 16 groups by the residual delay relative to the bin center. The forward model integrates a pulse over a bin and the approximate intra-channel dispersion spread. A 140,201-parameter residual convolutional model predicts a nonnegative profile. The same model also trains on examples in which each tick has been averaged across all 16 groups. All 69,120 training inputs were simulated. See the [program](neural.py), [record](primary/training.json) and [weights](primary/weights.npz).

## Before viewing reference shapes

The [initial plan](plan.lock.json) identified two routes to a development result. The [selection rule](POWER.md) included two small files and six records with strong coarse model signals. [The score specification](SCORES.md) was written after the synthetic experiments and channel prediction test. The [forecast manifest](forecasts.json) commits all 34 full-band predictions and 8 predictions limited to matched frequencies. These development data were never a blind confirmation set.

We use only one global time shift and one positive scale per estimate. The residual energy divided by the reference energy is zero for a perfect match. We deliberately select each baseline by its **lowest mean error** across the panel. This favors the comparator. Eight real cases pass the coverage and reference-signal screens.

| Event | Neural | Same model without phase | Inverted catalog fit | Scrambled | Reversed |
|:--|--:|--:|--:|--:|--:|
| FRB20181231C | .1159 | .1160 | .1668 | .1141 | .1655 |
| FRB20190102A | .0624 | .0749 | .0953 | .0812 | .0608 |
| FRB20190106B | .1245 | .1480 | .1514 | .2730 | .6234 |
| FRB20181221A | .0382 | .0332 | .0436 | .0391 | .0841 |
| FRB20190110A | .0519 | .0711 | .0255 | .0835 | .1194 |
| FRB20181221B | .0144 | .0247 | .0827 | .0787 | .1406 |
| FRB20181220A | .0847 | .1442 | .1170 | .1585 | .2348 |
| FRB20181209A | .0260 | .1438 | .0257 | .0660 | .1308 |
| **Mean** | **.0648** | .0945 | .0885 | .1118 | .1949 |

Averaging away the phase costs 31.4% of the error measured against the blind model. Across these eight selected observations, removing any one leaves a gain of at least 19.6% over the best blind comparator and 19.4% over the best phase-aware comparator. The respective object bootstrap intervals with comparator reselection are 10.5–54.1% and 7.0–43.9%. They are descriptive. A bright selected set need not resemble weaker unselected bursts.

**Component counting failed.** A continuous score for two or more peaks reached AUC 0.575 versus 0.679 for the coarse fitted count across 34 events with 14 positives. The synthetic close-pair test also favored positive deconvolution. This is a reason for caution in interpreting small peaks.

[Complete results](comparison.json) include common-dispersion sensitivity, finer and broader smoothing, every method, and per-event diagnostics. An independent set of analysis choices or a more direct use of the fitted parameters may change the result. The high- and low-rate data can share noise. Catalog dispersion measures come from the full-band fit. Both issues limit scientific interpretation.

Read [the stronger comparisons](FOLLOWUP.md) before interpreting a method advantage. They use the actual hardware time counters and an independent physical fit.

## Reproduce

From the repository root, install the packages in requirements.txt and PyTorch 2.10.0. The stored forecasts were made with CPU inference using the CUDA 12.8 build on Windows x64. Keep at least 6 GB free. The first run transfers about 1.8 GB. All later checks can run offline. Existing inputs must agree with the recorded digests. A network interruption can use part of the transfer allowance even if it leaves no complete file.

~~~sh
python -B sampling/test_study.py
python -B sampling/intake.py --fetch development
python -B sampling/intake.py --check
python -B sampling/held.py --check
python -B sampling/power.py --bytes 200000000 --get FRB20181231C FRB20190102A FRB20190106B FRB20181221A FRB20190110A FRB20181221B FRB20181220A FRB20181209A
python -B sampling/power.py --check
python -B sampling/study.py --labels
python -B sampling/study.py --check
~~~

The last command checks bitwise identity of the forecast arrays in the reference environment. CPU instruction set and library changes may affect floating-point results. It never rewrites the frozen files. To retrain separately on a compatible NVIDIA card use the following command and choose an unused directory name.

~~~sh
python -B sampling/neural.py --save replication
~~~

The original training run lasted 50.92 seconds to the final update and 51.735 seconds through the diagnostic panel on an RTX 3070. Peak reserved memory was 112 MiB and the highest sampled GPU temperature was 35 °C. Local electricity was unmetered. The study used no cloud units.
