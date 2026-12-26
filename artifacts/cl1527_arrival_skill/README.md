# CL1527 · The arm learned its early response but lost a weak pair

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/arrival_skill.py) · [Assisted practice](../../scripts/continual/arrival_skill_run.py) · [Fit](fit.json) · [Score](../../scripts/continual/arrival_skill_score.py) · [Records](results.json) · [Energy check](../../scripts/continual/arrival_skill_balance.py) · [Breakdown](balance.json) · [Tests](../../tests/test_arrival_skill.py)

**Keep CL1442.** The early movement supplied enough evidence to cut mean absolute error on the next two encoder increments from 2.15 to .72 counts. Five extra weak pairs in practice became one displaced pair on different releases. The other versions of the new skill failed on exactly the same drop.

## Learn during the unchanged opening

Start each setup from the same generic joint response. At the first optical revision, fit a seven-tap response for each pitch joint by recursive ridge regression. Use the increments actually sent before this read and changes in the quantized encoders through this read. Accumulate only these opening data across drops. This needs no additional probe. The base player's startup and prior lessons are still present.

On low observed rebound ratio (<.75) replace its next rate decisions through 7.5 exchanges past the revised crossing. The first three fitted taps estimate quick motion per axis. Use that estimate to shift optical phase by joint, and condition rates on it, the shoulder–elbow difference, activation reference, current displacement and previous applied increment. Enforce the same request and write limits. Resume the practiced readout from the resulting position and rate. The strong branch kept every original command on this screen.

The new skill was trained with simulated assistance on [CL1513](../cl1513_paired_lift/README.md). Project archived rates onto the new readout, then optimize its 36 weights for 60 generations of 80 using the original and ±1 rad/s initial x spin. Simulated contact scores and command costs guide practice. The action function sees no setup or contact labels. Twenty-two of 32 practice releases were eligible. CL1502 and CL1508 reuse 12 launch IDs and their histories were kept separate.

## Separate development releases

Use the 24 base releases from [CL1521](../cl1521_preload_feedback/README.md) on the four familiar rigs. Freeze only the new response, swap shoulder and elbow estimates, or discard previous openings. All inherit the same CL1442 history, activation, optical inputs, roll, pan and expiry. Encoder errors below use the next two *baseline* changes conditional on the baseline command sequence. The third column is the count on the weaker material alone. Consecutive hits from contact two must have lift >50 mm/s, rise ≥45 mm and precede expiry.

| Motor | Practice hits / weak pairs | Screen weak hits / pairs | Screen all hits / pairs | First-drop hits | Encoder error, counts |
|---|---:|---:|---:|---:|---:|
| CL1442 | 28 / 0 | 17 / 3 | 26 / 6 | 5 | — |
| Online | 33 / 5 | 16 / 2 | 25 / 5 | 5 | .719 |
| Fixed response | 32 / 5 | 16 / 2 | 25 / 5 | 5 | 2.148 |
| Exchanged | 28 / 1 | 16 / 2 | 25 / 5 | 5 | 3.733 |
| Current opening only | 32 / 5 | 16 / 2 | 25 / 5 | 5 | .888 |

The first-drop errors were .794 online and 2.351 fixed. On subsequent openings, carrying memory reduced error from .907 to .704. Online and fixed pitch commands differed on all 16 eligible releases. All players retained 20 openings, missed four, had median one, and none reached three, four or eight. First drops in order were 2, 1, 1, 1. On .62 → .84 → .62 the online motor earned 9 → 9 → 7 vs 9 → 9 → 8, losing the final drop on the fourth rig. Four of five practice gains were on the first rig, including the repeated launch 150203.

At −1 and +1 rad/s x spin, weak pairs were 2 and 2 online vs 3 and 2 unchanged. At rise gates 35, 40, 45, 50, 55 mm the online motor earned 29, 27, 25, 22, 21 vs 27, 26, 26, 22, 22. The primary gate stays at 45 mm.

## Where the extra lift went

In a [post hoc calculation](balance.json) on the 13 common weak third contacts, mean lift rose 129 → 175 mm/s and mean third rise only 30.20 → 31.27 mm. The ball met the paddle 21.63 mm higher on average than at the previous contact with CL1442 and 31.05 mm higher online. One additional third touch on 151932 rose just 33 mm.

Use the [CL1513](../cl1513_paired_lift/README.md) vertical approximation for outgoing speed, with second rise h, change in contact height d and third lift u.

    v ≈ .62 √(2g max(h − d, 0)) + 1.62 u

Average the two possible orders for substituting h and d. The mean contributions were **+74.8 mm/s from lift, −6.3 from second rise and −68.3 from climb**. A higher third contact cost speed on 12 of 13. This approximation missed observed third rise by 1.17 mm on average, at most 3.41 mm. It omits tilt, friction and discrete timing. On 151933 lift grew 218 → 266 mm/s, adding an estimated 77.8 mm/s. Climb grew 21.08 → 34.80 mm, costing an estimated 90.0 mm/s. Actual rise fell 46.98 → 44.77 mm. The approximation puts both above threshold. Use the native score.

## Motion and scope

Medians over matched 30 Hz five-axis windows through the reading after the last active write. Speed in °/s, jerk per speed in s⁻². Rapid turns recur within three reads above 3°/s. Count exchanges where final travel clipping exceeded the request acceleration bound. Hold travel covers 500 ms, extending the last command if necessary.

| Motor | Issued speed / jerk per speed | Turns / rapid | Measured speed / jerk per speed | Turns / rapid | Clips | Median hold ° |
|---|---:|---:|---:|---:|---:|---:|
| CL1442 | 26.77 / 644 | 353 / 64 | 16.89 / 550 | 242 / 25 | 37 | .821 |
| Online | 26.17 / 624 | 295 / 48 | 17.90 / 488 | 217 / 16 | 30 | .828 |
| Fixed | 26.68 / 617 | 297 / 50 | 17.87 / 499 | 206 / 9 | 34 | .846 |
| Exchanged | 26.31 / 634 | 293 / 47 | 17.17 / 521 | 207 / 10 | 35 | .846 |
| Current | 26.21 / 625 | 295 / 48 | 17.86 / 491 | 213 / 14 | 33 | .846 |

Worst hold was 3.115° for all. Fewer abrupt clips and turns came with slightly higher median hold travel. These windows differ from the shared portion of two active histories in CL1519. The conditional reissue reproduced 101 practice and 87 screen contacts to within 2.1 × 10⁻¹³ SI. After divergence, cameras, prior player memory and support are stale. No new hold offers, independent active play, table revisit, physical readiness or evaluation claim. See [CL1532](../cl1532_arrival_skill_alternative/README.md) for the separate question of vertical repeatability.

From a disposable checkout without these generated JSON files, run the modules below in the project environment with one numerical thread. Training, scoring and diagnosis used 49.78, 3.39 and .59 CPU seconds including reaped children, 53.76 total, excluding inspections and tests. CPU changes affect dependent hashes.

```sh
.venv/bin/python -m scripts.continual.arrival_skill_run
.venv/bin/python -m scripts.continual.arrival_skill_score
.venv/bin/python -m scripts.continual.arrival_skill_balance
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_arrival_skill.py
```
