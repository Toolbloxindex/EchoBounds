# EchoBounds

**How much of a fast radio burst fits between two clock ticks?** A radio telescope measures many frequencies simultaneously. Each measurement averages the light over a short interval. Interstellar dispersion shifts when the burst reaches each frequency. After subtracting the delay, those intervals line up at slightly different positions in the pulse. This experiment asks whether their different start times tell us anything useful about the missing pulse shape.

A model trained on 69,120 artificial signals recovered the smoothed shape of eight selected real bursts with mean normalized error 0.0648. Giving the same network only the average of each tick raised the error to 0.0945. An inverse of the conventional fitted model scored 0.0885. The model failed a separate test of counting components. These are **development results**.

A more demanding test removed the fitted time shift, used hardware counters and left gaps between training and evaluation frequencies. The original network scored 0.1339, against 0.1202 for the strongest conventional combination. The difference matters because it changes what we can claim about machine learning. [Methods, independent review and training replication](sampling/FOLLOWUP.md)

The [60-event confirmation](trial/PROTOCOL.md) separates the measurement question from the learned advantage. We fixed the cohort, preprocessing, weights, rival families, decision thresholds and code before retrieving the new signals. [Manifest](trial/manifest.json) · [Decision record](trial/plan.lock.json)

## Start with the evidence

| Question | Data and finding | Read |
|:--|:--|:--|
| Do offsets predict new observations? | 29 of 34 bursts improved on withheld frequency blocks. A shuffled control improved 2. | [Channel experiment](sampling/cross.json) |
| Do they recover the shape? | Eight selected observations with 30.72 µs reference power. Test assumptions and selection matter. | [Development study](sampling/README.md) |
| Can a single intensity curve resolve two echoes? | A sampling-phase ceiling at 100 solar masses removes 13.87% of the nominal exposure, short of the 25% threshold. | [Proof and independent calculation](cadence/README.md) |
| Can these two proposed examples disprove a delayed copy? | Neither passes a preselected held-frequency discrepancy screen. | [Candidate audit and simulation](ECHOES.md) |

## Scope

All empirical signals originate from CHIME/FRB. The two data products observe the same arrival with different processing and can share noise. Pulse morphology varies with frequency. An improvement after aligning and smoothing the signals cannot establish the true number of components, a sub-bin arrival time, a gravitational lens or the intrinsic emission process. A fine display grid need not imply fine physical resolution.

The reference [CHIME/FRB intensity release](https://doi.org/10.11570/25.0066), [beamformed release](https://doi.org/10.11570/23.0029), [parametric fit model](https://arxiv.org/abs/2311.05829) and [morphology study](https://doi.org/10.3847/1538-4357/ad9b11) provide the data and scientific context. The source observations remain with their custodians. This repository contains original code, simulated-model weights, file digests, study decisions and evaluation summaries.

Reproduce each result from the corresponding study page. Python 3.12 is the reference environment. The data downloaders use external public archives. Check available disk space and transfer allowances before fetching observations.
