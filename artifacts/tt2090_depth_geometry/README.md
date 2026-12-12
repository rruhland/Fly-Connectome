# Deep returns are possible, but the learned choice is fragile

On six deep arrivals from TT2081 the original online player contacted the ball every time and failed every return. **A camera-initialized teacher found solutions to all six.** [TT2091](../tt2091_deep_native/summary.json) reissued all six from the original launch through an actual legal return. Earlier event histories matched and the largest departure speed component error was below 8e-11 m/s. These were separate historical interventions, each chosen after practice on that shot. The best direct rule tested below returned three of 18 held arrivals.

## What the teacher needed

[TT2090](summary.json) gave each starting point four batches of 24 trials with matched random variations. Each winning offset was tested on 16 further perturbations. All training runs use native simulation. The geometric teachers use privileged diagnostics, including actual table separation. The camera method uses the TT2034 posture and clock from the first public observation. Trial selection still uses a simulator during practice.

| Starting point | 15 earlier alerts | 6 TT2081 | Of six, also won ≥12 perturbations |
|---|---:|---:|---:|
| Camera | 9 | 6 | 2 |
| Camera posture and geometric timing | 8 | 4 | 2 |
| Geometric lob | 6 | 4 | 2 |
| Geometric drive | 4 | 1 | 0 |
| Two-knot stroke | 4 | 2 | 0 |

Changing the contact estimate alone did not help. In particular, 4537, 14180 and 2784 all admitted camera-based solutions despite the previous bank of 61 strokes failing on them. Stability and transfer remain limitations.

## Practice on disjoint arrivals

[TT2102](../tt2102_deep_drill/0/prior/protocol.json) used the TT2080 deep request on each earned reply. It kept physical paddle trajectories, timed reach checks and fallback behavior. These drills reuse earlier rosters with TT994 and carry its memory through each 12-start block. They are deliberately concentrated on depth. [TT2103](../tt2103_drill_cuts/summary.json) reissued 10,556 commands. All 48 legal arm returns received physical replies. The TT1781 optical alert flagged all 43 actual deep arrivals with no false positives, and TT994 returned none legally. First three blocks supplied 31 deep arrivals, last block 12. The six from TT2081 also stayed out of the new practice. These 18 are development cases, with historical outcomes previously inspected.

[TT2104](../tt2104_depth_practice/summary.json) learned an additional direct movement for alerts, using identical perturbations, five rounds of 17 attempts each. Carry starts from the TT2051 readout. Cold still has the table-trained TT2034 posture and clock. When a batch has no successes, the full variant uses the best failures and the wins-only variant keeps the current target.

| Start and practice | Training before → after | Held 12 | Held 6 |
|---|---:|---:|---:|
| Zero residual, both outcomes | 1 → 2 | 2 | 0 |
| Carry, both outcomes | 4 → 2 | 1 | 0 |
| Zero residual, wins only | 1 → 1 | 1 | 0 |
| Carry, wins only | 4 → 5 | 1 | 0 |

[TT2105](../tt2105_individual_drill/protocol.json) instead trained individual movements on the 31. It found 23 winners and kept each separately. [TT2106](../tt2106_depth_transfer/summary.json) tested every winning adjustment and the unadjusted rise on every approach. Excluding each training shot's own option left coverage of 17/31. At the nominal time the bank covered 6/12 and 4/6. No held arrival had an option that won at the nominal time and one control early and late. A single fixed movement could cover at most two of 18. Nearest source and paired legal prediction returned one each. Fitting motor offsets directly returned two. Predicting cost rank returned three.

[TT2107](../tt2107_timed_transfer/summary.json) predicted ranks for each movement at three timings. Only the first column represents the direct decision. Additional tries require a teacher and replay of the same incoming ball.

| Ordering | First | By 5 | By 12 | By 24 | By 72 |
|---|---:|---:|---:|---:|---:|
| Learned timing and movement | 3 | 5 | 5 | 10 | 15 |
| Learned movement, nominal only | 3 | 5 | 9 | 10 | — |
| Shuffled timing and movement | 0 | 3 | 6 | 9 | 15 |
| New random offsets and timings | 1 | 4 | 5 | 7 | 11 |

Two direct choices also won one quarter tick early and late. None of the six TT2081 shots won on the first timed choice. The advantage over random practice by five attempts was one, below the required three. No promotion or established online benefit.

## Opponent experiments

[TT2100–01](../tt2101_vertical_audit/summary.json) reranked regular brushed shots using a rebound goal conditioned on the previous ball. This applied to four of 16 receipts. [TT2110–11](../tt2111_rebound_audit/summary.json) extended the comparison to high arcs and unbrushed strokes. The opponent chose the second proposal six times in 12 comparisons. It answered 21/21 and the median was two with one immediate failure. The player returned 3/4 high contacts, 3/9 wide, 0/8 projected low, 0/7 deep, 6/14 multi-change and 1/6 consecutive multi-change arrivals. Two replies repeated within all five thresholds. The largest upward speed change was 0.9911 m/s. Both partners missed the 1 m/s switch criterion. The second pilot's largest error between predicted and measured rebound was 0.045 m/s rounded up. Both pilots reused the same 12 starting assignments.

## Reproduction

Use the checkout's virtual environment with `PYTHONPATH=.:src`, one BLAS, LP and OpenMP thread and `MUJOCO_GL=egl`. Run `.venv/bin/python -m pytest -q tests/test_tt2090_depth_geometry.py`. Input hashes, training and replay audits are part of the tests.

For full regeneration start with these experiment result directories absent in a separate checkout. Invoke each matching module with `.venv/bin/python -m scripts.experimental.<module>`. Use separate processes for the following commands.

- TT2090 uses `design`, then `run SLOT` for 0–2, then `report`. TT2091 takes no arguments.
- TT2100 uses `design`, `play 3`, `witness`, then TT2101 takes no arguments. Repeat for TT2110 using `play 1` and TT2111.
- TT2102 uses `design`, then `play SLOT` and `witness SLOT` for 0–3. TT2103 takes each slot number then `report`.
- TT2104 uses `design`, `run MODE` for the four names in its protocol and `report`. TT2105 uses `design`, `run SLOT` for 0–2, and `paired`. Run TT2106 then TT2107 without arguments.
