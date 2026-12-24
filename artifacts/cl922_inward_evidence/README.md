# CL922 · Intermediate observations improved the warning, six faults had enough lead

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/inward_evidence.py) · [Results](results.json) · [Tests](../../tests/test_stroke_attribution.py)

After the previous legal return, wait four cycles from the first inward reading, then take the first inward observation on the opponent side within .55 m of the center line. Stop immediately at the ordinary cue if it occurs first. Use earlier projection-to-cue pairs and [CL921](../cl921_stroke_risk/README.md) outcome memory to estimate risk. All intermediate readings could be projected. Eighteen approaches needed the ordinary cue. The median lead was five cycles. This replay made no changes to actions.

| CL914 follow-ups | Shots | Faults | First reading Brier | Intermediate rule Brier | True / false warnings |
|---|---:|---:|---:|---:|---:|
| All, including fallback | 113 | 24 | .1554 | .0851 | 14 / 2 |
| Strictly before cue | 95 | 16 | .1318 | .0785 | 9 / 2 |
| At least four cycles before cue | 73 | 10 | .1121 | .0608 | 6 / 1 |

Lead groups are defined by when the intermediate rule fired. The first-reading column uses the same shots. For all approaches fixed practice had .0887 error, cold .1050, scrambled .1762, arrival .1265 and frequency .1703. Counts can be misleading when the early subset is easier. Only ten of 24 failures even had four cycles available under this rule. Six warnings met that deadline, below the required twelve. Keep the cue-time signal for diagnosis. Do not use this rule to trigger early motion.

At 60 Hz the additional lead ranged from zero to eight control cycles. The counts for each lead were 18, 6, 7, 9, 13, 11, 11, 31 and 7. Reproduce with `python -m scripts.continual.inward_evidence` on the committed CL921 results. Recorded CPU 1.38 seconds.
