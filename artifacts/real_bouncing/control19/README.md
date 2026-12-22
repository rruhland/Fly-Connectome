# Control 19 · Measured and internal command histories

[Protocol](PROTOCOL.md) · [Development](mixed.json) · [Decomposition](../../../scripts/continual/bounce_alignment.py)
· [Replay report](../../../scripts/bouncing/motor_report.py)

CL694 integrates an internal target twice per 30 Hz command. The motor
learner fits measured displacements and read-back target increments once
per exchange. For each decision isolate the change to the command from
the updated coefficient relative to its table value. Only even horizons
have new observations. Use the same linear interpolation between horizons
and the same goal and velocity. Evaluate this change on both histories.
The report gives the largest absolute difference among the five axes,
in nominal 4096-count encoder ticks before limiting and rounding.
A difference of half a tick does not imply that the issued command changed.

On the Control 17 mixed development panel full carry exceeded half a
tick on 37 of 325 send queries and three of 352 intermediate queries.
The largest differences were 2.813 and 0.913 ticks respectively. Fresh
had zero such cases in 411 send and 444 intermediate queries and maxima
of 0.292 and 0.218. Read-only instrumentation reproduced all original
fresh and carry fields on all four drops, including exact heights,
first changed commands, motor traces and update counts.

| Controller | Rises by drop | Total | Early | 12–20 cm | Height MAE, mm |
| --- | --- | ---: | ---: | ---: | ---: |
| Fresh | 15, 16, 15, 16 | 62 | 14 | 50 | 26.72 |
| Carry | 15, 17, 11, 9 | 52 | 13 | 31 | 39.51 |
| Send only | 15, 16, 16, 12 | 59 | 14 | 43 | 29.13 |
| Aligned | 7, 15, 8, 9 | 39 | 14 | 24 | 38.97 |
| Frozen | 8, 16, 16, 16 | 56 | 14 | 52 | 19.94 |

Suppressing the update on intermediate steps gained seven against
carry, five from 14003 alone. Also using the measured state for the
send correction lost 20 against send only and 13 against carry. It
lost to fresh on every release. The development criterion failed.
Leave replication seeds unused and retain the read-only diagnostic.
Measured and private states differ, but simply substituting one in
the learned residual fails to repair the problem. An acknowledged
increment describes the total target movement over an exchange, while
the original command generator accumulates two internal contributions.

Run `python -m scripts.bouncing.alignment_score mixed` under the
[Windows practice setup](../vision09/README.md). Pass one or more numeric
practice JSON paths to `python -m scripts.bouncing.motor_report` for
a no-device check. It first verifies replay. In a resumed trial only
new evidence enters the grouped advantage report. This fixes an earlier
reporting error that credited saved evidence to the first completed
pair of the next drop. No target calculation depended on that report.
