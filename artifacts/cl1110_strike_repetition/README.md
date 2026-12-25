# CL1110 · Better tracking left every legal outcome unchanged

[Protocol](PROTOCOL.md) · [Teacher](../../scripts/continual/strike_repetition.py) · [Results](results.json) · [Tests](../../tests/test_strike_repetition.py)

Take the 12 archived CL914 low losses from [CL936](../cl936_motion_search/README.md). Start the teacher at first inward sight with advance knowledge of the eventual optical cue. Fit 32 motions per launch, with both faces, both pan directions and a variable contact time. Use the historical speed scale and a three-tick onset. Rehearse each twice from exactly the same native state. The error between desired and measured joint positions at the last whole tick through intended impact adjusts displacement. The change in that error over three ticks adjusts terminal speed. The corrections are bounded. Rotate the same feedback rule across axes as a control. No native rewards enter the updates.

| Attempt | Median tracking error in rad | Contacts | Legal | Stable | Launches with stable option |
|---|---:|---:|---:|---:|---:|
| Initial | .02318 | 114 | 40 | 25 | 2 |
| First correction | .02119 | 109 | 40 | 25 | 2 |
| Second correction | .01986 | 109 | 40 | 25 | 2 |
| Rotated once | .02740 | 112 | 40 | 23 | 2 |
| Rotated twice | .03623 | 105 | 35 | 20 | 2 |

The median is over 380 matched traces with all required joint observations. All 384 proposals per round enter the contact and award counts. Stable options win nominally and at both ±1 mm offsets. The ordinary early CL929 anchor won two launches nominally and one stably, matching CL936. The repeated teacher had stable wins on games 8 and 17 only. The final aligned corrections left every proposal's nominal and stable award unchanged. CL936 feedback search found four stable launches under a comparable proposal count. Neither covers half the losses.

Reject practice that only tries to track these proposed motions more closely. Six launches had no contact anywhere in the fitted set even with the advance cue. That warrants examining the task space and feasible preparation before spending more computation on repetitions. These selected failures and correlated teacher trials cannot estimate live returns, retention or real arm performance.

Run `python -m scripts.continual.native_batch repetition_trials 0 1 2 3` then `python -m scripts.continual.repetition_score`. Recorded CPU 61.95 s.
