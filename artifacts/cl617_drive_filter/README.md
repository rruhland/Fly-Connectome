# CL617 · A tracking filter confuses moving slowly with a weak command

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/drive_filter.py) · [Verification](../../scripts/continual/drive_filter_score.py) · [Evidence](results.json) · [Tests](../../tests/test_drive_filter.py)

We replayed 93 CL510 arrivals in four streams of six launches each. After the common four-command prefix the simulator scales joint increments and clips them at the original limits. Each stream goes through ordinary, altered, opposite alteration, return to first alteration and ordinary blocks. Half start with .78 and half with 1.22. Blocks are hidden. The base rates and their public optical revision are supplied by CL486. The original reference at the end of the prefix is known. Later references are hidden. The arm sees its own issued commands and rounded encoders, with no simulation gain or contact information. Each shot restarts from a previously recorded physical state. This synthetic perturbation changes the command mapping within a swing and leaves recovery outside the experiment.

Each control cycle, the learner integrates the past commands under 17 gain hypotheses and compares the resulting references with measured joint angles. Bias and tracking tolerance come from disjoint table experience. Use a heavy-tailed likelihood. Compensate the estimated gain and cumulative reference discrepancy. Each new opportunity mixes 80% of the previous posterior with 20% initial belief. Reset starts from the original prior every time. Uniform uses the same scale across joints. Informed divides by the true gain up to saturation.

| Legal shots | Original | Uncompensated | Carry | Reset | Uniform | Informed |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary / 38 | 27 | 27 | 16 | 19 | 16 | 27 |
| Weaker / 29 | 20 | 16 | 12 | 12 | 12 | 19 |
| Stronger / 26 | 22 | 18 | 13 | 12 | 11 | 22 |
| Total / 93 | 69 | 61 | 41 | 43 | 39 | 68 |

On the 43 repeated altered opportunities, mean absolute gain error at the second command was .048 with carry vs .220 reset. It rose to .242 vs .255 by command eight. Among amplified trials the median estimate by then was .60. The learner displaced 24 wins and saved four against uncompensated. The tracking model assigns too much evidence to transient lag. Retire it and [model the movement itself](../cl618_drive_motion/README.md).

Native callbacks ran under separate encoder streams. Independent execution confirmed actions, contact, departure, landing and award. Reissued all policies from logged packets. Across 3,743 carry calls median, p99 and peak were .056, 1.95 and 39.01 ms, including scheduler stalls under load and excluding sensing, base policy and transport. This does not establish real-time readiness.

Under CL510 settings run `python -m scripts.continual.native_batch drive_filter 0 1 2 3` then `python -m scripts.continual.drive_filter_score`. Primary implemented and verified the study. Recorded CPU time 115.51 s.
