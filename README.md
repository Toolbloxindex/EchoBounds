# EchoBounds

**Can measurements taken about once per millisecond retain faster detail?** In one held sample of fast radio bursts, using within-tick timing reduced reconstruction error by 10.49% relative to the same neural network with those offsets removed. In a later sample, the gain fell to 6.94%. The best conventional method had lower error than the timed network in both comparisons.

[Open the research note](note/EchoBounds.pdf) · [Download the interactive explorer](https://raw.githubusercontent.com/Toolbloxindex/EchoBounds/main/EchoBounds.html) · [Reproduce the results](REPRODUCE.md)

Save [EchoBounds.html](EchoBounds.html) and open it locally. The self-contained exhibit includes every one of the 92 held records, reasons for exclusions and an error breakdown for each usable burst. Compare the same network with and without timing information, then change the comparator to the strongest conventional method. The sampling lab uses a synthetic two-pulse example. It contains no measured waveform.

## Three different decisions

| Question | Decision | Evidence |
| --- | --- | --- |
| Do channel offsets carry measurable information? | **Yes in the first confirmation.** Weaker evidence in the next time block. | On 54 eligible bursts, direct high-frequency agreement was 0.208 against −0.006 with shuffled phases. In the later 25, it was 0.094 against 0.053. |
| Is the network demonstrably better than conventional reconstruction? | **Stop.** | The strongest conventional estimator beat the network on both guarded comparisons. On the first whole band, the neural advantage of 5.23% had a 95% resampling interval from −6.16% to +15.42%. |
| Can a slow measurement identify the best candidates for follow-up? | **Stop.** | On 25 eligible new cases, a weighted score achieved a rank correlation of 0.542. Signal strength reached 0.536 and selected a stronger top group. Four of seven required conditions failed. |

Research closed after the final preassigned time block. The 13 records linked to repeaters were never used in either held comparison. This repository is a measurement study. It establishes no lens detection, intrinsic microstructure, individual pulse count or new source.

## Why this can work

A telescope integrates brightness over a short interval. Interstellar dispersion shifts when the pulse reaches each frequency channel. Once the integer part of that shift is removed, the integration intervals still begin at different fractions of a tick. If channels share some of the same pulse shape, those differences can expose information that averaging the channels too early would discard.

We tested this idea against a faster power trace registered by hardware clock counters. The main measurement comparison predicts with one set of frequency channels and checks against a disjoint set with a gap, then swaps directions. That reduces shared noise. Both measurements still come from the same receiver. Dispersion estimates, sample selection and frequency-dependent pulse structure matter.

## Follow the evidence

1. [Signals and timing](sampling/README.md) covers the original simulation-trained model. [Stronger baselines](sampling/FOLLOWUP.md) and [a second device](sampling/cloud/README.md) test robustness. Neither the eight development comparisons nor the exploratory frequency tests count as confirmation.
2. [First protocol](trial/PROTOCOL.md) · [60 records](trial/RESULT.md) · [independent numerical audit](review60/SUMMARY.md). The audit also identified a data-access problem in how metadata blocks were fetched.
3. [Correction and evidence](erasure/README.md). Before the forecast commitment, aligned metadata requests intersected 7,334,808 bytes of power storage. No power values from those reads entered the predictions. A second retrieval excluding every such byte regenerated all 6,300 forecast arrays exactly. The later study used exact guarded reads from the start.
4. [Final protocol](later/PROTOCOL.md) · [32 records and the negative ranking result](later/RESULTS.md) · [reporting repair](coverage/REPAIR.md). An optional calculation originally tried to access a missing coverage value for an already failed split. The corrected report verifies that the primary timing result was unchanged.
5. [Earlier echo tests](ECHOES.md), [the observation model](MODEL.md), [sensitivity](SENSITIVITY.md) and [the clock-phase limit](cadence/README.md) document what led to this study. These are narrower investigations with separate outcomes.

## Sources and scope

CHIME/FRB provides the [intensity products](https://doi.org/10.11570/25.0066) and [beamformed observations](https://doi.org/10.11570/23.0029). See the [catalog](https://doi.org/10.3847/1538-4365/ae3828), [baseband study](https://arxiv.org/abs/2311.00111), [pulse morphology analysis](https://doi.org/10.3847/1538-4357/ad9b11) and [fitburst](https://arxiv.org/abs/2311.05829) for context. The source observations remain with their custodians. This repository distributes original software, simulation-trained parameters and derived evaluations. No endorsement is implied.
