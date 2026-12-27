# CL1933 · Can the arm predict what changing the movement would buy?

**Keep the paired travel estimate as a diagnostic.** The sign was correct on 47 of 48 returns. Taking the more upward movement identified 31 of 35 stronger first lifts but only 7 of 17 improvements in consecutive power count. Even substituting actual travel yielded 7 of 17. A better estimate of this movement alone would leave a credit problem.

## What could be known

These are development reuses of CL1916, with outcomes and the CL1921 study already seen. [Protocol](PROTOCOL.md) fixed the readout and checks before measurement here. Four physical setups × six offers × two material laws give 48 paired decisions, with the laws sharing setups. The sample is too small for a transfer claim.

CL949 compared movement predictions retrospectively. Here both forecasts are possible before either distinguishing write. Refit Ready from 60 public commands and encoders, use completed rehearsal history alone for both and reset every six offers. At the first common optical revision erase later observations and this write, verify identical evidence and use the absolute detections without retiming the films. Estimate joint and optical displacement responses using the preceding data and shared prefix. Freeze the CL1921 feedback terms, project nine reads from each practiced field and integrate the response to the difference of command increments. The earlier path cancels in this linear estimate. The first five projections matched CL1921's computation and the expected speed difference reproduced its archived rehearsal other minus policy on all 48. This estimate uses neither future writes nor material, setup or contact labels. It is a conditional approximation to the rate actors.

For scoring alone a passive log records the simulated flexible face center at every substep. Interpolate both z traces at the same five public times, subtract rehearsal from mixed, then take travel differences. All 96 realized tapes reproduced their nominal contact records and 13 timing grades at each of two heights. Four no-release films stayed inactive. No new actuator or launcher commands were issued.

All offers had forecasts and supported, unexpired intervals. The revision preceded the earlier actual powered opportunity by 60–118 ms (median 85). Constant offer 5 (zero-based) had under two reads left. The estimated center came after the earlier contact in five pairs, but the interval from one read before to one read after included both actual contacts in all 48. All observed following opportunities were later than the recovery window. A missing following lift scores −1 (9 rehearsal, 11 mixed). No expired lifts at those two opportunities.

## Paired travel

Mean absolute error in mm. Recovery starts at +1 read and ends at the column shown. The first interval spans −1 through +1 about the predicted return.

| Forecast | Return | +2 | +3 | +4 |
|---|---:|---:|---:|---:|
| Zero difference | 1.037 | 2.790 | 8.880 | 18.338 |
| Rigid face | 0.932 | 1.272 | 3.040 | 4.234 |
| Latest prior movement | 0.372 | 0.718 | 1.821 | 3.285 |
| Reversed prior face correction | 1.395 | 2.221 | 5.497 | 7.670 |
| Accumulated with five projected reads | 0.447 | 0.745 | 1.790 | 3.600 |
| Accumulated with nine | 0.447 | 0.745 | 1.771 | 3.172 |

Accumulated Spearman correlations were .854, .826, .840 and .812. The lone sign miss at return was constant 18 (−1.099 predicted, +0.112 actual). On first offers return rank correlation was −.524 across eight pairs. Later it was .927 with 40/40 signs correct. Later return error was .435 vs .346 latest and .940 rigid. At +4 it was 2.796 vs 2.932 latest and 3.946 rigid. The advantage over latest never reached the specified 10%. Omitting setup 3 also erased the +4 advantage over rigid. The evidence favors learning the face correction, with little justification for long memory here.

## What it buys

Signs compare only changed outcomes. Spearman ranks include ties. The first lift is contact index 1 after the passive drop. Margin uses the smaller normalized speed or height surplus with clipping as specified in the protocol. Power is the CL1916 consecutive count.

| More useful travel | First margin | Following margin | Power count |
|---|---:|---:|---:|
| Predicted up at return | 31/35 (.444) | 19/37 (−.279) | 7/17 (−.330) |
| Actual up | 32/35 (.610) | 18/37 (−.400) | 7/17 (−.416) |
| Predicted down through +4 | 10/35 (−.104) | 14/37 (.333) | 10/17 (.325) |
| Actual down | 10/35 (−.446) | 14/37 (.532) | 10/17 (.447) |

All recoveries favored mixed by both predicted and measured direction. This vote simply repeats one actor. It gains seven powers under speed dependence and loses four under constant restitution. Omitting one setup changes its pooled gain from +3 to between −2 and +6. The upwards vote ties rehearsal in every omission.

| Vote | Powers | Opens / pairs / triples | 50 mm | Floors 45 / 50 | Wins / losses vs rehearsal |
|---|---:|---:|---:|---:|---:|
| Rehearsal | 75 | 48 / 27 / 0 | 72 | 72 / 64 | 0 / 0 |
| Up (12 mixed) | 75 | 48 / 25 / 2 | 72 | 73 / 66 | 2 / 2 |
| Down (48 mixed) | 78 | 48 / 24 / 6 | 72 | 74 / 66 | 10 / 7 |

Both upwards wins (speed 21 and 23) retained all timing grades and tails but raised measured rapid turns by three and two and measured jerk per speed by 16% and 17%. Both losses displaced pairs (constant 19 and 21). Of ten mixed wins all retained timing, five retained tails, zero passed the issued movement checks and zero passed the measured checks. One missing full tail across the 96 tapes cannot qualify. These are individual votes under a common earlier rehearsal history. They do not simulate how a changed choice would alter future memory.

Next test a forecast of the ball's departure and its following arrival conditioned on both candidate movements, with smoothness checked before awarding a gain. No hardware, flex calibration or safety conclusion follows from these simulated trajectories.

## Reproduction

From the repository root with the CL1916 and CL1921 archives present. The score and summary used 15.48 CPU seconds together.

```bash
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl
taskset -c 3 .venv/bin/python -m scripts.continual.movement_contrast_score
taskset -c 3 .venv/bin/python -m scripts.continual.movement_contrast_rank
taskset -c 3 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_movement_contrast.py
sha256sum -c artifacts/cl1933_movement_contrast/files.sha256
```

[Results](results.json.gz) include per-offer forecasts, paired face measurements, grade records and 403 input checksums. [Summary](summary.json) includes each law, first and later attempts and setup omissions. Totals are powers, openings, pairs, triples, 50 mm powers and both floors. Gate counts are timing, issued motion, measured motion and complete tail.
