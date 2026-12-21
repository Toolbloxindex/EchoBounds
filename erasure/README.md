# Two checks of the data boundary

The original forecast code opened the HDF5 dataset for its shape and metadata, using aligned 128 KiB HTTP requests. It never indexed the power array before freezing the estimates. The block cache nonetheless received bytes adjacent to the requested metadata. A literal byte-level reading of the [original protocol](../trial/PROTOCOL.md) was therefore violated. We retained the original acquisition record and scores. These tests are later audits, separate from the original lock.

## Exclude every power byte

An [independent review](../review60/SUMMARY.md) found that 118 of 271 pre-lock range requests overlapped some part of power storage. Of the 7,334,808 overlapping bytes, 1,199,574 intersected a strip later selected for comparison on 23 events. Two nominal scoring windows were involved.

[rebuild.py](rebuild.py) took only file size, event ID and power array extent as layout hints. It obtained the original metadata again, splitting HTTP ranges to **exclude every power byte**. It filled gaps with zeros and separately stopped the HDF5 reader if it tried to access even a single byte in the excluded region. The code generated the inventories again, repeated frequency selection and generated all waveforms and spectral diagnostics from the slow records and newly read metadata.

* Additional retrieval cost was 24,019,046 bytes. It omitted 7,334,808 bytes of detector data.
* All 60 rebuilt inventories, selected frequency groups and diagnostics matched. All 6,300 array digests matched, comprising 29 candidate waveforms plus six complex or amplitude arrays in each of three groups on each of 60 events.
* A second, offline run from the restricted cache reproduced the [audit record](replay.json). These are checks on the numerical predictions, and do not erase the original protocol discrepancy.
* Omitting all 23 potentially overlapping strips left 32 eligible events and 16.29% relative loss improvement. That exclusion was made after measurement.

## Start again from the detector stream

The independent review could only see the reduced targets. We therefore implemented [a separate reader and reducer](detector.py) for eight deliberate stress cases. The set includes the first and last chronologically, both possible pre-lock scoring-window intersections, the most influential event, the invalid-support exclusion, one weak burst and the case with a near-zero prediction. This tests implementation fidelity on selected examples. It supplies no independent physical calibration or new statistical sample.

We downloaded 1,029,688,088 bytes of power again. The seven applicable power digests matched, and a separate channel-wise calculation of polarization means, robust screening, assignment to the two guarded splits and hardware-frame alignment reproduced all 21 valid targets and masks. The largest absolute deviation was zero at 12 decimal places. FRB20190214C had no usable channels after the first cut, reproducing the remaining failure. Only [counts and checksums](detector.json) were saved.

## Replay

From the repository root after replaying the main trial, run the following. The two networked commands have their own bounded download ledgers and operate on the original public records.

~~~sh
python -B erasure/rebuild.py --fetch
python -B erasure/rebuild.py --check
python -B erasure/detector.py --repeat
~~~

The metadata replay refers to the published commitment and checks freshly computed arrays against the original digests. Source changes or floating point differences can prevent a byte-for-byte match. The detector script fetches the eight strips in memory and keeps only metrics. Use a fresh cache for the optional detector replay. The 1.44 GB transfer limit includes earlier calls with the same cache.
