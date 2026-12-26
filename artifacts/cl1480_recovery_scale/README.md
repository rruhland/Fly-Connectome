# CL1480 · Table recovery gives little evidence for the start of a bounce

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/recovery_scale.py) · [Tests](../../tests/test_recovery_scale.py) · [Per-activation distances, summaries and 19 input hashes](results.json)

**Reject direct reuse of existing recovery examples.** Neither ordinary return to home matched any active three-exchange sequence of requests **and** encoder changes in Desk 65 or CL1442. [CL916](../cl916_smooth_recovery/README.md) smoothed the whole recovery, previously costing 17 returns. It supplied 28 of 297 recorded and three of 1,404 simulated active matches. All disappeared when the preceding motion had to match too. On CL1442 even the requests alone never matched any opening or first measurable command reversal in any of the six table banks.

## Where overlap fails

Each cell shows target windows with a request match / with the same donor also matching measured changes. Use all 24 development games from each archive. The approach includes follow-through up to recovery and faults up to the last read. Recovery starts at its logged cue and ends at the next request or last read of the point. Use all valid overlapping windows from both 60 Hz phases. Separate changing pitch requests from holds.

| Table donor | Desk 41–50 /153 | Desk 51–58 /144 | CL1442 original /571 | CL1442 livelier /833 |
|---|---:|---:|---:|---:|
| [CL909](../cl909_intercept_games/README.md) approach | 45 / 14 | 43 / 12 | 17 / 4 | 8 / 1 |
| CL909 recovery | 41 / 0 | 39 / 0 | 19 / 0 | 1 / 0 |
| [CL914](../cl914_stroke_replication/README.md) approach | 40 / 11 | 46 / 13 | 9 / 2 | 5 / 1 |
| CL914 recovery | 40 / 0 | 40 / 0 | 22 / 0 | 1 / 0 |
| CL916 approach | 38 / 12 | 41 / 13 | 9 / 2 | 1 / 1 |
| CL916 recovery | 44 / 14 | 40 / 14 | 26 / 2 | 1 / 1 |
| Other Desk activations | 109 / 64 | 123 / 66 | — | — |

- **Scale.** Of 1,689 active recovery windows on CL909 only 38 stayed within eight counts on each of nine 33 ms changes. CL914 had 19 of 1,126 and CL916 had 98 of 1,838. On the later Desk recordings the median closest joint error across all 18 components fell from 31 counts with CL914 recovery to five with CL916. Both still missed all 31 opening windows and eight first reversals on the joint criterion. Other Desk activations matched 18 and six. The pooled recorded control reproduced [CL1363](../cl1363_sequence_overlap/README.md) exactly at 232 request and 130 joint matches.
- **Prior motion.** Adding the midpoint condition lost no active recovery matches. Requiring the preceding measured increment reduced CL916 recovery to zero matches on each target. Preceding evidence existed for 143 / 136 / 539 / 801 active windows in column order. The first window has no prior. Desk control retained 50 and 46. CL1442 had 126 opening windows on each surface and 26 and 29 first reversals with a complete three-command window. A reversal before the third write is ineligible.
- **Held targets.** Require three intervals with unchanged pitch references and at least one measured change of two counts or more. CL909 recovery matched 9/17, 12/12, 19/31 and 1/1, dropping to 2, 7, 6 and 0 after requiring similar preceding motion. These coincidences give no assurance about physical settling.
- **Next test.** The 159 CL909 recoveries with another cue had median 74 ticks and minimum 39 from recovery onset (1,233 and 650 ms). This includes the movement itself. Before changing the player, check if slowing only the final small travel to home can create comparable changes **with similar initial motion** while preserving next-cue readiness. Keep approach, large movements and interruption at a new cue intact. Reject if it displaces prior wins. A monotone finish alone cannot supply a reversal.

## Measurement and reproduction

Read public Desk exchanges and [CL1442](../cl1442_renew_motion/README.md) online observations only, 32 activated drops and four inactive waits per surface. The two panels reuse seeds. Round angular positions to 4096 counts per revolution before differencing. Use reference changes from each table read to the read two ticks later, retaining the intervening reference separately. For targets, each issued reference precedes its response by one read. A matching donor has maximum absolute component error at most two counts across all three pitch joints and all three intervals. For the midpoint check compare the first half of each table increment to the full target increment. The last check adds encoder travel over the prior interval, which may precede recovery but stays in the point. Hold comparisons exclude any intervening table write that changes its reference. The scores describe overlapping development samples across unlike mechanisms and poses. They cannot predict a changed action or establish hardware performance.

Run from the repository with the pinned public Git object available. Default execution rebuilds in memory and checks every saved value except CPU. Use `--record` only in a checkout without results.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_recovery_scale.py
.venv/bin/python -m scripts.continual.recovery_scale
```

Seven tests passed including an independent dense distance check. Single-core Python CPU 2.91 s plus 2.83 s verification. Before index reuse the identical scores took 12.23 s. Times exclude imports, inspections and tests.
