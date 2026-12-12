# TT1943–48 · Reusing successful strokes on different arrivals

**Eight lessons from the new rapid games increased five-attempt recoveries from 4 to 10 of 24 prior faults on different launches.** Six of those ten worked on the first attempt. Applying the nearest lesson to every shot also displaced 27/31 wins. This is useful evidence about practice efficiency. The deployed player still needs to recognize when a replacement motion helps.

## What could a teacher recover?

[TT1940](../tt1940_live_impact/README.md) supplied 26 earned prior follow-ups. Movement 27 recovered every prior fault recoverable by the 38 small adjustments tested on 19 eligible shots. Eleven of the full 26 were prior faults.

[TT1943](protocol.json) shifted complete reference trajectories from [TT1931](../tt1931_phase_transfer/README.md) at control six. A teacher could recover **6/11** faults among 129 phase adjustments in native trials. [TT1944](../tt1944_practice_audit/summary.json) used earlier binary outcomes from 85 other approaches. After a loss, reduce the weight of earlier examples that succeeded with that movement by 90%, then choose the next untried movement. After eight attempts this found 5/11 vs four frozen, four with shuffled context, two with equal initial weights and 3.21 expected from uniform draws. It missed the planned two-shot gain over frozen. At 16 attempts frozen also reached five.

## Does it help to start sooner?

[TT1945](../tt1945_timing_transfer/protocol.json) optimized five signed joint targets at two times. The late condition kept the onset camera packet and target schedule but let TT994 control the first six steps. Warm conditions seeded half the first batch with earlier TT1550 successes and perturbations. All used the same random innovations. Each batch of 24 included retained elites. No gradients. Counts below are original faults with a solution.

| Practice on 11 faults | First try | By 24 | By 120 | Legal on ≥12/16 subsequent perturbations of a winning choice |
|---|---:|---:|---:|---:|
| Cold onset | 0 | 1 | 6 | 4 |
| Earlier lessons at onset | 1 | 2 | 8 | 5 |
| Earlier lessons at +6 | 0 | 0 | 6 | 5 |

The timing comparison met its two-shot criterion. The early sample advantage over cold missed it. The selected motion must itself win to count. For 14867 and 12137, eight late perturbations each succeeded after the selected motion failed. Thus the timing advantage is sensitive to budget and selection. On the five unsolved TT1943 faults, warm early and late both recovered 15314 and 14023. Cold solved only 15314. The other three were 4470, 3144 and 7899. [TT1946](../tt1946_native_timing/summary.json) verified all 20 winning programs by replaying each recorded prefix and issuing the new joint commands through native award. These were repeated attempts on the same arrival.

## Can prior work accelerate another case?

[TT1947](../tt1947_lesson_reuse/protocol.json) added the eight winning warm onset solutions to five earlier TT1550 solutions. All thirteen parameter vectors are distinct. The teacher orders movements by distance in the public onset camera and joint features from TT1453. A fixed program and onset observations set the joint rates. No further fitting on the evaluation cases. All 55 prior follow-ups on TT1703 and TT1745 used different launches and release fingerprints from the lessons. Both panels had previously been studied.

| Teacher proposals | Prior faults solved first / 24 | Solved within five / 24 | Prior wins retained on first / 31 |
|---|---:|---:|---:|
| Cold nominal plus four random draws | 2 | 2 | 1 |
| Five earlier lessons | 2 | 4 | 2 |
| Expanded set, closest first | 6 | 10 | 4 |
| Uniform order of expanded set, expected | 1.85 | 6.07 | — |

Within five attempts the old and expanded sets recovered 2 vs 4 of 12 faults on TT1703 and 2 vs 6 of 12 on TT1745. Evaluating all thirteen gave no further fault recoveries. The uniform-order comparison is a secondary calculation without replacement. [TT1948](../tt1948_reuse_witness/summary.json) independently reissued the first winning program on each of ten faults in the full simulated arena. Six were beyond the previous set's reach. No production student can know that a shot is a fault before acting. A deployed test must count displaced wins, including any harm on future exchanges.

[Practice](../../scripts/experimental/tt1943_active_practice.py) · [Feedback](../../scripts/experimental/tt1944_practice_audit.py) · [Timing](../../scripts/experimental/tt1945_timing_transfer.py) · [Native replay](../../scripts/experimental/tt1946_native_timing.py) · [Transfer](../../scripts/experimental/tt1947_lesson_reuse.py) · [Matched recoveries](../../scripts/experimental/tt1948_reuse_witness.py)

Run `.venv/bin/python -m pytest -q tests/test_tt1940_live_impact.py` from the project root with PYTHONPATH=.:src, EGL and one BLAS thread. For independent native witnesses, run the TT1946 and TT1948 modules with `run 0` through `run 3` followed by `report`. Retain original protocols and practice results, which include elapsed CPU time.
