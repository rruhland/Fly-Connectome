# CL928 · Two extra simulated returns came with much more command variation

[Protocol](PROTOCOL.md) · [Earlier state capture](../../scripts/continual/first_states.py) · [Readout](../../scripts/continual/first_move.py) · [Trials](../../scripts/continual/first_move_trials.py) · [Score](../../scripts/continual/first_move_score.py) · [Results](results.json) · [Tests](../../tests/test_first_move.py)

Replay every follow-up from [CL914 carry](../cl914_stroke_replication/README.md) from the first public inward reading after the previous legal return. The arm had been idle for the entire interval between this reading and the usual cue, two to 23 cycles. All 113 original contacts and legal outcomes matched. Native physics ran independently from this state, with recorded optical packets and practice histories held fixed across the alternatives. The earlier measurement comes from this shot. The learned prediction uses earlier examples only. No new streaks.

At each cycle before the cue apply the [CL927](../cl927_early_motion/README.md) prediction of the subsequent mean rate with a four-cycle ramp up and a four-cycle taper after eight. Join repays the displacement against the ordinary stroke by eight cycles before estimated contact. On 30 publicly flagged difficult movements, carry and its controls instead use a single differential correction from the optical body map to reduce the predicted off-center distance while penalizing changes in face orientation and depth. The earlier movement changes which joint positions fit within the remaining travel. Teacher refits [CL923](../cl923_reverse_reach/README.md) on those same 30 from the reached reference. On the other 83, all reuse the join rule with their own displacement. Recorded short-history optical revisions apply only after their observed delay.

| Movement | Contacts | Legal | Saved / displaced | Stable | Stable saves | Variation |
|---|---:|---:|---:|---:|---:|---:|
| Original | 100 | 89 | 0 / 0 | 84 | 0 | 3.45 |
| Join | 100 | 91 | 2 / 0 | 86 | 1 | 5.10 |
| Carry | 99 | 91 | 2 / 0 | 86 | 2 | 4.98 |
| Fixed CL909 | 99 | 92 | 3 / 0 | 86 | 2 | 4.97 |
| Cold updating | 99 | 91 | 2 / 0 | 85 | 2 | 4.86 |
| Scrambled | 97 | 89 | 1 / 1 | 83 | 1 | 4.89 |
| Correction alone | 98 | 89 | 0 / 0 | 82 | 0 | 3.43 |
| Teacher with anticipation | 100 | 92 | 4 / 1 | 86 | 3 | 5.09 |
| Teacher at ordinary cue | 95 | 84 | 0 / 5 | 77 | 0 | 3.54 |

Stable requires wins at nominal and ±1 mm starting height. Stable saves count prior nominal faults. Variation is summed absolute change across all five normalized joint commands including the initial and final transitions to rest, averaged over shots. The early teacher met the three-save diagnostic threshold. One stable rescue used the ordinary join and two used teacher refits. The direct learner rescued one of seven CL926 opportunities and one unflagged fault. All gains were on strong turns. No weak-turn or first-follow-up gains. Updating showed no improvement over fixed. Reject this prefix for its 44% increase in command variation. [CL929](../cl929_joint_pace/README.md) tests a continuous transition.

With the CL914 environment, run `python -m scripts.continual.native_batch first_states 0 1 2 3` then the same command with `first_move_trials`, then `python -m scripts.continual.first_move_score`. Use a disposable checkout to regenerate the time-stamped manifests. Recorded Python CPU 287.45 s.
