# Repair to the coverage check

The three acquisition stages completed before the first score run. The first call to `execute.py record` stopped with `KeyError: 'whole'` in the additional weak-signal calculation, before a result or score file was printed or saved. The original source and manifest remain unchanged.

FRB20190617B has too few channels in split B. Its split result and diagnostic both consist solely of that failure. The original primary comparison in `trial/summary.py` already excludes a failed split. In the additional sensitivity calculation, `decision.py` tried to read the absent coverage fraction before testing that failure.

After the interruption, [replay.py](replay.py) asserts the exact type and identity of this failure. It uses zero only to reject this failed split in the coverage predicate on a temporary copy. It independently checks membership by testing failure first and asserts exact equality of the complete original timing result on the unmodified records. The failed burst remains in the all-ranked yield and its original diagnostic is saved. No value is imputed to an accuracy measure. There is no change to the primary ranking, split, sample size threshold, comparator, random seed or endpoint.

Use `python -B coverage/replay.py check` as the last replay command. The first four commands in the registered plan stay the same.
