# Selecting high-rate comparisons

This is a development set. The 35 early names were selected by date before inspecting arrays. Some published component counts and other summaries had been seen. The first 14 ordinary-intensity records gave 13 improvements on the primary channel split and 12 on its reversal in the simple derivative test. The greater challenge is recovering the profile after removing temporal integration.

Before reducing the power arrays to aligned reference profiles, select eight observations. The first two are the smallest files considered in the metadata pilot. Both are retained even though their frequency coverage is sparse. Add the six largest model-to-channel-noise norms among the remaining eligible events within the first 28 chronological records available at this stage. Use the original long-window eligibility for this selection. Keep the final seven members of development for a later selection check. Failed rows remain in the denominator. The norm is the Euclidean norm of the published intensity model after dividing each channel by its empirical off-window standard deviation.

| Early comparison | Selection |
| --- | --- |
| FRB20181231C, FRB20190102A | Smallest known archives |
| FRB20190106B, FRB20181221A, FRB20190110A, FRB20181221B, FRB20181220A, FRB20181209A | Highest reference norms |

Each new high-rate comparison uses up to 200 MB, as one contiguous channel interval. Select that interval solely using the published coarse model before reading the corresponding power levels. Use the largest sum of interpolated nonnegative coarse model fluence. The two small observations cover all available channels. Preserve measured gaps, the original time step, DM used for coherent dedispersion, and the exact byte ranges. Retain at most one received file region in memory. Reduce power to 30.72 microseconds by requiring nine of twelve frames in each polarization, keeping their means separate through averaging. Exclude a channel when less than half of the reduced samples have both polarizations.

A separate score specification will precede comparing the reconstruction models. The raw reference measurements use the same event, telescope, and ultimately the same incoming signal. They can share noise with the intensity data. Their fine temporal sampling is independent of the waveform assumed by any intensity model. They do not prove an intrinsic emission mechanism.
