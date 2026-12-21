# Faster structure in a slow recording

## What the archive can tell us

A CHIME intensity sample integrates nearly a millisecond of radio light. Dispersion makes the residual sub-sample alignment differ across frequencies. If those offsets carry useful time information, a prediction built from one set of frequency channels should match a separate, faster recording on different channels. Both recordings are made by the same instrument. They can share systematic errors and source structure.

[We fixed the tests and thresholds](PROTOCOL.md) before measurement. The test material is the next 60 apparent one-off sources after development with both public releases available. The [assignment](identity.json) retains links for provenance. Each event gets one vote. We committed 29 forecasts per split by hash before decoding any high-rate signals. Some initial metadata requests transferred adjacent power bytes. All forecasts reproduced when those bytes were excluded. See the [acquisition correction and raw-detector audit](../erasure/README.md). We then read 30.72 µs power samples from the [public beamformed release](https://doi.org/10.11570/23.0029). We used the hardware frame clock for alignment. The only amplitude fit was a single nonnegative multiplier per comparison.

Fifty-four of the 60 events qualified in all primary comparisons. FRB20190214C failed the beam support requirement. FRB20190320A, FRB20190322A, FRB20190423D, FRB20190519G and FRB20190612A were below the signal threshold of eight. No replacement was made. The later 32 one-offs and 13 linked repeaters are outside this comparison.

## Timing passed all fixed tests

For the strongest separation test, one frequency group provided input and another, separated by guard channels, provided the target. Then we swapped roles and averaged the two directions within each burst.

| Quantity | Aligned | Control | Paired effect and 95% resampling interval |
|---|---:|---:|---:|
| Smoothed waveform loss, lower is better | 0.306455 | 0.342375, phase-averaged | 10.49% reduction [4.36%, 18.39%] |
| Spectral skill above 0.5 cycles per tick, higher is better | 0.084339 | 0.046879, phase-averaged | +0.037460 [0.01440, 0.06681] |
| Direct Fourier agreement | 0.207958 | −0.005630, shuffled | +0.213588 [0.14164, 0.28876] |

Timing reduced waveform loss on 36 of 54 bursts. Its relative gain barely cleared the preselected 10% floor. Spectral skill improved on 28, with one tie. The mean is stronger than the median. The gain is concentrated in some events.

The last row comes from linear projection, without a neural prior. Direct agreement was positive on 45 of 54 bursts and beat permutation on 42. The median was 0.127773. Time reversal averaged −0.0378 and an eight-tick displacement −0.0091. One auxiliary test subtracted the fitted catalog profile from both records. Its agreement advantage over the analogous shuffle was 0.12608 [0.07325, 0.17944]. This was a diagnostic only.

## Distinct advantage for learning failed

On the full common interval, the frozen network had the smallest average loss at the fixed 0.10 ms smoothing. Beating the best rival in the sample was insufficient. We required positive lower limits after choosing the best competitor within each of 20,000 paired event resamples.

| Full-band comparator | Loss | Relative gain of network | Network wins |
|---|---:|---:|---:|
| Network using channel times | 0.201488 | — | — |
| Best timing-blind method | 0.237100 | 15.02% [6.20%, 25.93%] | 34/54 |
| Best conventional method using times | 0.212616 | 5.23% [−6.16%, 15.42%] | 35/54 |

The lower limit failed against an equal blend of a fine-grid reconstruction of the catalog fit and a fitted single-pulse estimator. On separate channels this conventional method had **lower** loss than the fixed network, 0.300496 versus 0.306455. A hybrid also scored well there. We kept the original decision and included all predictions in the comparison.

## Independent check

A [second implementation](../review60/SUMMARY.md) matched 31,008 numerical comparisons. In a date-cluster bootstrap, the disjoint relative gain interval was 4.78% to 18.00%. Removing any of four individual events brought the point estimate below 10%. Including the five otherwise usable low-SNR events gave 8.22%. Pairing the wrong bursts with similar peak times still produced mean agreement 0.10365. Shared timing can create apparent agreement. The selected-sample effect and its limits both matter.

The locked code floors squared model norm at 10⁻¹⁴ to scale nearly empty predictions. This changes two out-of-window comparisons on FRB20190519E relative to a literal scale-invariant formula. Neither affected a winning comparator or the decision.

## Limits

This result concerns information in sampled measurements and a specific prediction task. It does not determine a true peak count, prove the receiver error model, set physical temporal resolution, or establish new astronomical sources. The higher-rate power and intensity are measurements of the same emission. The dispersion measure and model parameters can use all frequencies. Instrumental coupling, noise correlation, chromatic structure, off-window calibration and unrecognized repeaters could affect both estimates. The event bootstrap measures sensitivity to the observed sample. It cannot remove those shared effects. A positive aggregate does not certify any individual waveform.

## Reproduce

See the [protocol and commands](PROTOCOL.md), [method code](../sampling/sideband.py), [all 60 scores](scores.json) and [input and forecast receipts](receipts.json). The original pre-measurement digest was `c49629157abc807c7329962fa8be60a0f7d3b8c75c659159f3fde8cbf9060563`. Replaying the saved local inputs produced the same scores with SHA-256 `6cee7ef7ffea89017c4c6bf6f70fc6d19c1a07b2da5a341a2f8d65d398c3d063`. The two stages metered 9,204,460,007 bytes. The fixed network ran on CPU in this test. No raw or reduced time-series arrays are included.
