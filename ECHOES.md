# Can we rule out a delayed copy?

**No for these two screened candidates.** We also stopped the claim that projecting a whole signal onto the admissible set was substantially better than testing one short interval at a time. It lost to the interval test under a stricter, fresh simulation.

## Observations

The [candidate search](https://arxiv.org/abs/2605.19653v2) reported two bursts with two prominent peaks. This comparison asks whether each can be represented by one unknown nonnegative light curve and an otherwise identical delayed, attenuated copy. Timing and intensity ratios are taken at their published values. The test allows a continuous delay between sample times, overlap of the two images, arbitrary pulse shape, and arrivals just outside the cropped window.

[Model and proof](MODEL.md) · [Test specification](SCREEN.md) · [Recorded contrasts](tables/audit.json)

| Observation | Delay | Direct / late | Usable channels | Same data | 64-channel split | 256-channel split |
|:--|--:|--:|--:|--:|--:|--:|
| FRB20190131D | 8.82 ms | 2.57 | 11,510 | 4.067 | −0.216 | −1.596 |
| FRB20211115A | 6.86 ms | 1.77 | 4,154 | 3.020 | −0.488 | −2.237 |

Each score divides a signed linear contrast by an estimated noise scale. A positive contrast could contradict an exact two-copy model if large enough to rule out noise and instrument effects. We designed the contrast on one set of frequency stripes and scored it on a second set. Neither object reached the preselected +4 criterion on both splits. Selecting and scoring on the same measurements produces much larger values, especially when incorrectly forcing a fractional lag to one integer.

The scientific null is narrow. Background subtraction, scintillation along different paths, overlap, frequency weighting and signal-dependent noise matter. The objects were selected earlier for looking promising. Failure to rule out a delayed copy provides no affirmative evidence for a gravitational lens.

## Why an apparent simulator win disappeared

For each scenario the [original experiment](SENSITIVITY.md) chose its own critical value on 2,400 positive controls. There were 1,200 further true echoes and 1,200 alternatives per scenario. The whole-curve distance detected 1,181 of 4,800 changes. The simple interval contrast found 1,807, but failed the false-rejection threshold in one cell with 17 of 1,200 positive controls. Excluding that rival gave the whole-curve method an apparent advantage of 21.875 percentage points over the remaining controls. That is a fragile comparison.

We made eligibility of the interval test a requirement, increased the calibration sample to 6,000 per scenario and raised the calibration quantile from 99.5% to 99.8%. An unsupported field prevented the first follow-up plan from saving before simulation. Its output remains [exploratory](tables/thresholds.json). We generated a [new, locked plan](tables/thresholds.plan.lock.json), recorded the source hashes and used independent random seeds before reading those follow-up results. The table shows only the [new test](tables/fresh.json). Each cell uses 3,000 fresh true echoes and 3,000 changed copies.

| Delay setting and additive noise | Interval false | Interval detections | Whole curve false | Whole curve detections |
|:--|--:|--:|--:|--:|
| 2019, Gaussian | 5 | 860 | 3 | 474 |
| 2019, resampled | 7 | 827 | 3 | 405 |
| 2021, Gaussian | 0 | 1,234 | 3 | 801 |
| 2021, resampled | 3 | 1,171 | 3 | 667 |
| **Total** | **15** | **4,092** | **12** | **2,347** |

All methods satisfied the 1% threshold in every cell. The interval score detected 34.10% of the simulated changes. The full projection detected 19.56% and the split-direction method 19.27%. Each changed waveform is just a counterexample to the injected conditions. It might still be compatible with some other physical source. The resampled backgrounds reuse parts of only two observations. These rates are conditional sensitivity checks.

## Replay from the project root

Download the two original files once, about 22.5 MB. No GPU is required.

~~~sh
python -B fetch.py
python -B test_cone.py
python -B audit.py --check
python -B sensitivity.py --check
python -B thresholds.py --check
python -B fresh.py --check
~~~

See [the original pilot record](tables/sensitivity.json) for all scores. The last three commands simulate independent groups and run numerical optimizers, so they can take several minutes. Use the pinned environment when checking exact numerical replays.
