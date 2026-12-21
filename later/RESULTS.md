# What remained on the final 32 bursts

**Stop for the proposed ranking.** A simple signal-strength score selected a better group. Two of the three results from the earlier work also merit care. Supplying the physical timing still helped the matched network, while the independent spectral contrast was weaker here. A conventional method outperformed the network.

The [protocol](PROTOCOL.md) was frozen at commit `a3a594d5f8c16380e22590ad239f0a1c6120e9c6`. The two-stage prediction, followed by measurement, used 4,731,758,662 recorded response bytes. Retrieving the small clock and coverage ranges touched zero bytes in the protected power extent. See [the receipts](receipts.json) and [the one reporting repair](../coverage/REPAIR.md). The prediction and measurement code, reference thresholds, sample and frozen rank score are unchanged.

## Flow

Of 32 previously unused one-off bursts, 31 supported a slow-data rank. FRB20190627C had an incompatible time or frequency grid. Three more lacked beam support. Another two were below the prespecified signal-to-noise threshold. Of the 26 left, one had too few channels on one side of the guarded frequency split. All 25 two-way comparisons met the coverage rule. Ranking the entire 31 before screening placed 10 eligible cases in the top ten. The remaining 21 included 15 eligible cases. Counting unavailable values as zero gave mean yields of 0.187 and 0.023.

## Fixed tests

| Endpoint | Required | Observed | Result |
|---|---:|---:|---|
| Spearman correlation | ≥ 0.50 | 0.542 | Pass |
| Edge over strongest of twelve | ≥ 0.05 | 0.005 | Miss |
| Top eight mean agreement | ≥ 0.35 | 0.200 | Miss |
| Difference from remaining 17 | ≥ 0.15 | 0.156 | Pass |
| 95% lower bound for difference | > 0 | −0.041 | Miss |
| Top eight advantage over shuffled phases | ≥ 0.15 | 0.137 | Miss |
| Top eight matched timing gain and spectral skill | Both > 0 | 8.68%, +0.052 | Pass |

A broad signal-strength estimate had a correlation of 0.536 and selected eight cases with mean agreement 0.240. The resampled 95% interval for the correlation edge, reselecting the best rival in each draw, ran from −0.498 to +0.231. The top-group gap interval ran from −0.041 to +0.450. Adding the two weak cases left a 0.045 edge and mean agreement 0.179 in the top group. The result still failed. The [full scores](scores.json) include all methods and controls.

## Earlier timing claim on this block

Across the 25 guarded comparisons, the timing-aware network reduced loss by 6.94% relative to its matched blind version, 95% interval [1.88%, 14.75%], winning on 18 bursts. The earlier threshold was 10%. Spectral skill improved by 0.0347 [0.0035, 0.0803]. Direct upper-frequency agreement was 0.0941 versus 0.0531 under shuffle. The difference was 0.0410 [−0.0521, 0.1401], substantially less secure than on the preceding 60 cases. The disjoint learned model incurred 7.16% more mean loss than the best timing-aware conventional method. The original decision code returned insufficient sample for both repeat tests.

These are secondary transport diagnostics on one receiver and less than three weeks of arrivals. No individual burst, intrinsic timescale or detection of new structure follows. The evidence supports keeping timing in a controlled comparison. It does not justify using this rank to allocate follow-up resources.
