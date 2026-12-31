# CL2125 · Remembering what happened after a setup change

**Memory helped after the first new attempt. Its first reaction to a change was weaker.** With four drops in each condition, keeping [CL2123](../cl2123_lift_bank/README.md) memory earned 608 triples after changes and restoration. Starting each attempt from scratch earned 550. Clearing memory just where the environment changed reached 645. That last comparison uses a change signal withheld from the learner. The new attempt at selective recall reached 605 triples with 26 more pairs than unconditional memory.

## Paired histories

Each of 256 unfamiliar synthetic installations first presents four drops. Next, under a separate copy of each history, change just the material response, the actuator and grip, the release and optical timing, all three, or nothing. Four new attempts follow. Then restore the first setup for four previously unseen drops. All conditions have the same first four physical offers, a paired set of middle scenarios and the same four final offers. Each choice changes body movement and observations within that attempt. These are simulated separate starts from neutral. The 8,192 changed and returning scores per learner contain **256 distinct starting setups**. The final four offers repeat across intervention arms, so the evidence is paired. The condition with no change is reported separately. No approach reached eight.

All active decisions use the prior six feedback functions. Recall stores up to 40 summaries of the arm, face and ball response, including mistakes. It combines utility estimates from empty, recent and similar past experience. Weights depend on initial optical height and movement, age, lateral offset and speed, and exposure interval. Every usable attempt enters memory immediately. Joint feedback stays active through the same expiry. No change indicator except in the marked control. The body and attachment are varied separately from rebound conditions. The observer is an approximate camera projection, with no wrist image requirement or true image detector. There is no physical performance claim.

| Policy | Openings | Pairs | Triples | Four | Triples at 25 / 50 mm | Measured jerk per speed |
|---|---:|---:|---:|---:|---:|---:|
| Similar histories | 5367 | 2352 | 605 | 130 | 724 / 569 | 599 |
| Ongoing CL2123 | 5340 | 2326 | 608 | 131 | 725 / 575 | 599 |
| Clear every time | 5329 | 2342 | 550 | 111 | 679 / 513 | 603 |
| Told where to clear | 5395 | 2397 | 645 | 145 | 784 / 605 | 601 |

Counts require powered lifts in order from the second physical contact. Each must reach 45 mm of simultaneous rise and separation with the local surface moving up over 50 mm/s. Scores include 104 nonactivations. In the 1,024 baseline attempts before changes, CL2123 earned 68 triples vs 55 reset and 63 with recall.

| Changed attribute | Recall pairs / triples | Ongoing | Clear every time | Told where to clear |
|---|---:|---:|---:|---:|
| None | 602 / 179 | 602 / 178 | 576 / 148 | 590 / 174 |
| Material | 564 / 160 | 549 / 162 | 571 / 143 | 584 / 159 |
| Arm and grip | 590 / 148 | 590 / 148 | 581 / 129 | 595 / 156 |
| Drop and optics | 624 / 164 | 623 / 156 | 594 / 141 | 610 / 161 |
| All three | 574 / 133 | 564 / 142 | 596 / 137 | 608 / 169 |

## When memory helped

Over the changes, the first attempts gave 74 triples with recall vs 70 ongoing and 75 reset. The next three gave 232 vs 229 and 203. On restoration first attempts earned 48 vs 50 and 56 and the next three earned 251 vs 259 and 216. On the first new drop, losing a pair can already prevent the learner using an improved late response. Initial pairs after change were 293 vs 289 and 309.

Recall changed 1,911 issued histories relative to ongoing learning, first differing at median read index 12 including waiting. It gained 68 triples and lost 71. Relative to reset it gained 155 and lost 100. Removing the best installation leaves +43. With 2,000 bootstrap samples using 16 complete generation batches to preserve pairing, the central 95% intervals on these two differences were −22 to 17 and −1 to 110. On the three subsequent attempts only, the intervals vs reset were +8 to +50 after the change and +3 to +66 after restoration. The phase counts are dependent. Avoid adding separate uncertainty bounds.

**Keep CL2123 as a comparison.** The new recall method failed to improve on it consistently. The simultaneous shift is especially costly. Test how a learner can detect changes to the actuator response and the incoming ball separately from changes in the appearance of a particular drop. A clear-at-boundary control passes extra information and cannot count as autonomous recognition.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/recall125.py) · [Tests](../../tests/test_recall125.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.recall125_chain
taskset -c 0 .venv/bin/python -m scripts.continual.recall125_score
.venv/bin/python -m pytest -q tests/test_recall125.py
```
