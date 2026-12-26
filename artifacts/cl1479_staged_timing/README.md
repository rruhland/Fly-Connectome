# CL1479 · Correctly identifying the command delay did not reliably improve play

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/staged_timing.py) · [Checks](../../scripts/continual/staged_timing_score.py) · [Results](results.json) · [Tests](../../tests/test_staged_timing.py)

**Stop using estimated delay alone to choose stroke duration.** A local estimate correctly identified every one of 47 delays by cycle four. Its median of 3.5 led the four players, and it beat a fixed correction on six starts. Yet deliberately exchanging one and three cycles produced two more total returns. The experiment does not establish that exchanging them helps either.

| Use of command delay | Complete scores | Total | Median | Contacts | Turns/s | Jerk/speed |
|---|---|---:|---:|---:|---:|---:|
| Measure at cycle four | 5 9 3 6 4 1 2 2 1 4 | 37 | 3.5 | 42 | 8.34 | 967 |
| Fixed two at cycle four | 11 1 1 5 2 1 1 2 2 2 | 28 | 2 | 31 | 7.49 | 984 |
| Reflected at cycle four | 2 3 1 6 14 1 2 2 2 6 | 39 | 2 | 46 | 7.90 | 971 |
| Retain from prior stroke | 4 3 1 1 2 1 1 6 1 4 | 24 | 1.5 | 29 | 7.68 | 983 |

Use [CL909](../cl909_intercept_games/README.md) development starts 15–24, disjoint from [CL1478](../cl1478_motion_onset/README.md). Cross one and two cycles of added camera delay with one and three of command delay. Each camera age is equally frequent under both command delays. The first three players begin with camera age alone. At cycle four the reflected control adds four minus the estimate, while the local player adds the estimate itself. Retain also uses the last estimate at cue. Each has its own continued optical learning. All estimators recovered the delay at revision. Retain had 27/34 right at cue and revised seven times.

Compared with fixed, local gained 16 returns and displaced seven. It stayed ahead by one without its biggest gain. Compared with reflected it gained 11 and lost 13. It fell eight behind without its best gain. Dropping the reflected player's best gain would instead leave local eight ahead. Local vs retained gained 17 and lost four, still seven ahead without the largest gain. None had an immediate miss. These are short, serially dependent histories.

## Why timing can change scores without saving openings

All 40 first feeds were legal. On every opening the local player first differed from fixed and reflected exactly four cycles after the cue, before transport. Raw observations matched through application of that first different command. No optical revision changed the opening commands. The first legal arm returns landed a median 133 mm apart vs fixed and 193 mm vs reflected. The players then faced different replies and learned from different data. The altered opening is a causal difference. The whole score gap includes later conditions as well. The earlier local result of 51 on eight games cannot be attributed to better timing knowledge alone.

The reactive opponent returned 126 of 128 legal shots. On 11812 local carried four through the opponent miss to nine after the next serve. On 3691 fixed carried two and then failed. A separate count across CL1472 and CL1476–79 verifies 152 completed games, 154 serves and 510 returns against the placement records, excluding every initial service event. The first version of the opening distance check selected the serve. The corrected scorer requires a legal landing after the player cue and checks the first delivered leg. No game or score changed. Local faced 25 multi-attribute changes on 36 replies. No opponent qualification or claim about population rates.

## Implications

Test a learned model of the effect of a bounded joint correction on the returned ball, including uncertainty and whether the movement leaves time to recover. The high count with the wrong timing rule warns against using encoder prediction alone as a proxy. Compare actual contact, early failures, opportunities on the next shot, and displaced wins on matched entries. Keep measured tracking separate from the task. [CL1480](../cl1480_recovery_scale/README.md) also limits which small-motion lessons can plausibly transfer to the real arm.

Reproduce in a disposable checkout as in [CL1472](../cl1472_table_queue/README.md) with module `staged_timing` and scorer `staged_timing_score`, keeping preceding results. CPU for live play, native checks and final scoring 751.40 s. No transfer or hardware experiment here.
