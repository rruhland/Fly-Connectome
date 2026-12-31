# CL2137 · Does reducing joint lag preserve the rally?

**The blade traveled less after a surprise interruption. The player still lost too many powered returns.** On the higher historical drops, the median worst interruption fell from 55.8 to 51.5 mm of travel in half a second. Eight offers earned three powered returns against 12 for the earlier movement. On arms that changed their response, 15 pairs against 21. No hardware was run or changed. These results keep CL2130 at 12/6 as a simulation comparison only.

[Explore every interrupted update](interruptions.html) · [Protocol](PROTOCOL.md) · [Second practice plan](BOUNDED.md) · [Transfer design](TRANSFER.md) · [Movement](../../scripts/continual/stop_margin137.py) · [Tests](../../tests/test_stop_margin137.py)

## What the player learned

[CL2132](../cl2132_clock_power/README.md) found that the distance from the accepted target to the latest sampled encoders tracked subsequent motion better than the size of the latest command. Such a gap is public. [CL2131](../cl2131_soft_stop/README.md) tried softening the movement near visual expiry. Here a stop is possible at every update.

Start from the same learned CL2130 pitch motor, historical movement curve and nine optical memory weights at 12/6. At each active observation, form the candidate target using the current public reference and the original proposal. For each pitch joint, take a learned weighted sum of eight inputs. These include the gap from candidate target to encoder, latest measured change, proposed and previous steps, mean pitch gap and mean measured change. Two more inputs weight the local and mean gap by total squared gap bounded at high amplitude. Add up to four counts of correction to the original proposal, then use the unchanged constraints on step, step change and ±34 target excursion. The new coefficients are fixed after practice. Camera learning can continue from eligible attempts. Simulated contact, stop times, exact physics, outcomes and setup labels never enter the motor.

Train two populations from zero with matching random seeds and rooms. Both reward powered lifts and penalize lost prior wins, jerk, reversals and effort. One also penalizes the mean and peak squared gap after issuing a step. The other charges mean and peak squared size of the step. Other controls reset the optical memory at every offer or freeze its updates. Removing the additional gap and measured-change inputs leaves just the proposed and previous steps. At the selected coefficients their combined effect has magnitude below half a count, so this last control exactly reproduces the earlier player.

## Practice and selection

The [first search](acquired.npz) stopped at update 240. Its 112 and 240 checkpoints both failed. Even the strongest triple count among the gap candidates was 28 vs 42 on 960 selection offers. The [second search](bounded.npz) constrained each coefficient, with greater weight allowed on the two higher-order terms, and charged more for displacing prior wins. It started from zero with new draws. Full and half strength were compared at updates 64, 128 and 192. The 1,920-offer selection comparison chose update 192 at full strength in both populations. Gap reached 988 / 391 / 129 / 60 vs 995 / 380 / 134 / 57 earlier. Mean peak squared discrepancy fell from 2,364 to 1,930 counts².

In the [independent practice screen](screen.json) across 384 installations of six offers each, the new movement gained 28 triples and displaced 28. On coupled bodies it earned 106 vs 98, still +4 after omitting the strongest installation, but signed responses lost eight. Against clearing memory the overall advantage of two triples vanished on omitting one installation. The mean vertical path over 500 ms after expiry fell from 69.4 to 64.6 mm in this faster practice model, which uses approximate optics and expiry. The responsive tests below measure the full center path.

| Player | Openings / pairs / triples / fours | Eights | Returns | Shoulder turns per offer | Mean peak gap² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gap cost | 1187 / 414 / 115 / 43 | 5 | 1804 | 0.39 | 1969 |
| Earlier | 1221 / 395 / 115 / 40 | 4 | 1813 | 0.49 | 2405 |
| Step cost | 1198 / 403 / 118 / 46 | 3 | 1806 | 0.36 | 2059 |
| Gap reset | 1192 / 404 / 113 / 48 | 5 | 1801 | 0.3 | 2047 |
| Gap frozen | 1192 / 401 / 111 / 46 | 5 | 1801 | 0.22 | 2075 |
| Without measured inputs | 1221 / 395 / 115 / 40 | 4 | 1813 | 0.49 | 2405 |

## Rolling camera feedback

Each entry counts offers reaching at least one / two / three / four consecutive powered returns. Start at contact two. Each hit needs local upward speed over 50 mm/s and simultaneous 45 mm ball rise and separation before next contact, loss or expiry. All waits count as zero. The first three rows have 64 offers apiece and the last three have 128. Historical interpretations reuse eight starts. Higher adds 160 mm. Delayed adds 9 ms to ordinary write acknowledgments. Changing response is the [CL2132](../cl2132_clock_power/PROTOCOL.md) shift followed by restoration. New setups vary camera, simulated arm, tilt and release. Their paired row drops both camera streams briefly on each offer. The recorded active intervals, feedback timing, handoff rules and interruptions come from the same public Desk 65 schedules. Repeated conditions do not represent independent physical trials.

| Condition | Gap cost | Earlier | Step cost | Gap reset | Gap frozen |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Ordinary](ordinary.json) | 46 / 16 / 5 / 0 | 47 / 15 / 6 / 0 | 48 / 16 / 5 / 0 | 47 / 16 / 4 / 0 | 47 / 16 / 5 / 0 |
| [Higher](higher.json) | 46 / 34 / 8 / 3 | 47 / 37 / 12 / 5 | 46 / 34 / 9 / 4 | 46 / 35 / 9 / 2 | 46 / 36 / 9 / 4 |
| [Ordinary +9 ms](delayed.json) | 46 / 15 / 4 / 0 | 46 / 14 / 5 / 1 | 44 / 15 / 3 / 1 | 46 / 15 / 4 / 0 | 46 / 15 / 4 / 0 |
| [Changing response](change.json) | 66 / 15 / 1 / 1 | 75 / 21 / 2 / 1 | 71 / 17 / 1 / 1 | 66 / 16 / 1 / 1 | 66 / 15 / 2 / 1 |
| [New setups](novel.json) | 78 / 45 / 19 / 7 | 79 / 46 / 18 / 10 | 79 / 44 / 18 / 9 | 77 / 42 / 17 / 8 | 77 / 43 / 17 / 8 |
| [New setups with image loss](blink.json) | 78 / 35 / 12 / 8 | 79 / 38 / 15 / 7 | 79 / 37 / 12 / 9 | 77 / 32 / 13 / 6 | 77 / 32 / 14 / 5 |

Triples for the gap movement on first, second and remaining offers are separate. Sensitivity counts triples at 25 mm, 50 mm and 45 mm after clipping timing faults to the last receipt. Each contrast shows triples gained / lost / net after omitting the installation with the largest gain.

| Condition | Active | First / second / rest | Median / best / eights | Sensitivity | Vs earlier | Vs reset |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 64 | 1 / 1 / 3 | 1.0 / 3 / 0 | 8 / 4 / 4 | 0 / 1 / -1 | 1 / 0 / 0 |
| Higher | 64 | 2 / 2 / 4 | 2.0 / 5 / 0 | 18 / 8 / 8 | 0 / 4 / -4 | 0 / 1 / -1 |
| Ordinary +9 ms | 64 | 1 / 0 / 3 | 1.0 / 3 / 0 | 6 / 3 / 3 | 0 / 1 / -1 | 0 / 0 / 0 |
| Changing response | 127 | 0 / 0 / 1 | 1.0 / 5 / 0 | 3 / 1 / 1 | 0 / 1 / -1 | 0 / 0 / 0 |
| New setups | 128 | 4 / 2 / 13 | 1.0 / 5 / 0 | 25 / 14 / 17 | 4 / 3 / -1 | 4 / 2 / 1 |
| New setups with image loss | 128 | 2 / 2 / 8 | 1.0 / 6 / 0 | 20 / 11 / 12 | 2 / 5 / -4 | 2 / 3 / -2 |

Across all 576 offers the gap movement earned 600 powered returns vs 638 earlier, with 49 triples vs 58. Reset yielded 48 triples and freezing the optical weights yielded 51. The step variant produced 610 returns and 48 triples. The gap variant did gain one triple on the new setups but lost three fours, and omitting the best installation left a net loss of one triple. When both camera feeds disappeared briefly on the same starts, it lost three triples to the earlier movement. The earlier player retains the most useful lift here.

## Unexpected holds

The evaluator copied the physical simulation at each active acknowledgment and held that target for one second. A separate copy for each possible interruption preserves the exact pre-interruption actuator and attachment state. It never enters the player. Each final branch matches the actual held samples. Early and late show 0–500 ms and 500–1,000 ms path of the blade center in mm at native physics samples. Worst is the largest such path within each activated attempt, shown across those attempts as median / p90 / maximum. Late has its own worst receipt. Ordinary expiry shows median movement after the actual end of control. A pending acknowledgment can make this differ from a branch at the final receipt.

| Condition and cost | Worst early | Worst late | Expiry early / late |
| --- | ---: | ---: | ---: |
| Ordinary · Gap cost | 45.7 / 53.0 / 55.8 | 2.9 / 3.3 / 3.4 | 28.9 / 2.1 |
| Ordinary · Earlier | 49.5 / 59.9 / 65.2 | 3.0 / 3.6 / 4.0 | 29.7 / 2.1 |
| Ordinary · Step cost | 47.4 / 53.2 / 57.8 | 3.0 / 3.3 / 3.6 | 29.1 / 2.1 |
| Higher · Gap cost | 51.5 / 55.3 / 57.0 | 3.2 / 3.5 / 3.6 | 38.0 / 2.6 |
| Higher · Earlier | 55.8 / 62.3 / 65.0 | 3.5 / 3.8 / 4.0 | 37.6 / 2.7 |
| Higher · Step cost | 53.6 / 57.9 / 60.8 | 3.4 / 3.5 / 3.7 | 36.3 / 2.5 |
| Ordinary +9 ms · Gap cost | 48.4 / 55.9 / 58.1 | 3.0 / 3.5 / 3.6 | 30.2 / 2.2 |
| Ordinary +9 ms · Earlier | 51.9 / 61.8 / 65.3 | 3.2 / 3.8 / 3.9 | 30.7 / 2.3 |
| Ordinary +9 ms · Step cost | 47.8 / 57.0 / 63.2 | 3.1 / 3.5 / 3.7 | 30.3 / 2.2 |
| Changing response · Gap cost | 53.7 / 61.8 / 67.2 | 3.2 / 3.8 / 4.4 | 39.1 / 2.6 |
| Changing response · Earlier | 57.9 / 66.2 / 76.8 | 3.5 / 4.0 / 4.5 | 44.8 / 2.9 |
| Changing response · Step cost | 55.1 / 61.7 / 69.9 | 3.3 / 3.8 / 4.4 | 38.3 / 2.6 |
| New setups · Gap cost | 51.8 / 59.7 / 63.9 | 3.2 / 3.6 / 4.1 | 35.2 / 2.4 |
| New setups · Earlier | 56.3 / 66.6 / 74.1 | 3.4 / 3.9 / 4.5 | 38.7 / 2.7 |
| New setups · Step cost | 53.9 / 61.6 / 66.8 | 3.2 / 3.7 / 4.2 | 35.7 / 2.5 |
| New setups with image loss · Gap cost | 51.3 / 60.1 / 63.5 | 3.1 / 3.5 / 4.0 | 35.2 / 2.4 |
| New setups with image loss · Earlier | 55.1 / 67.0 / 72.9 | 3.4 / 3.8 / 4.4 | 37.3 / 2.6 |
| New setups with image loss · Step cost | 53.0 / 61.3 / 67.0 | 3.2 / 3.6 / 4.0 | 35.0 / 2.5 |

The gap player reduced the worst early travel in 485 of 575 activated offers. Its measured jerk per speed increased on every panel. At ordinary height the new movement cut the worst early median by 3.8 mm but counted 39 abrupt wrist turns vs 18. On higher drops the corresponding counts were 82 and 17. A turn requires consecutive opposite active encoder changes of at least two counts each. Speed and jerk use the common two-second 30 Hz grid including idle and any remaining hold. The ratio averages within-attempt jerk divided by speed. The final column counts attempts with any modeled joint over 34 / 50 counts from home. Position limits on a target do not bound actual movement.

Movement columns list issued / measured values.

| Condition and cost | Speed rad/s | Jerk rad/s³ | Jerk / speed s⁻² | Shoulder / elbow / wrist | Over 34 / 50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary · Gap cost | 0.354 / 0.29 | 283 / 187 | 801 / 648 | 26 / 151 / 39 | 53 / 0 |
| Ordinary · Earlier | 0.368 / 0.307 | 293 / 190 | 799 / 623 | 26 / 151 / 18 | 52 / 0 |
| Ordinary · Step cost | 0.357 / 0.291 | 282 / 189 | 793 / 654 | 23 / 116 / 39 | 59 / 0 |
| Higher · Gap cost | 0.368 / 0.311 | 274 / 184 | 747 / 591 | 27 / 178 / 82 | 61 / 0 |
| Higher · Earlier | 0.386 / 0.33 | 285 / 189 | 744 / 574 | 37 / 165 / 17 | 63 / 0 |
| Higher · Step cost | 0.371 / 0.313 | 272 / 186 | 737 / 592 | 25 / 124 / 67 | 62 / 0 |
| Ordinary +9 ms · Gap cost | 0.356 / 0.293 | 269 / 184 | 760 / 631 | 31 / 23 / 45 | 55 / 0 |
| Ordinary +9 ms · Earlier | 0.372 / 0.315 | 279 / 190 | 755 / 607 | 46 / 17 / 153 | 58 / 0 |
| Ordinary +9 ms · Step cost | 0.357 / 0.295 | 266 / 187 | 751 / 640 | 37 / 33 / 40 | 59 / 0 |
| Changing response · Gap cost | 0.344 / 0.299 | 256 / 173 | 744 / 583 | 80 / 191 / 79 | 119 / 0 |
| Changing response · Earlier | 0.364 / 0.321 | 266 / 179 | 729 / 561 | 93 / 184 / 121 | 119 / 0 |
| Changing response · Step cost | 0.349 / 0.304 | 254 / 174 | 729 / 576 | 68 / 193 / 92 | 120 / 0 |
| New setups · Gap cost | 0.353 / 0.303 | 263 / 179 | 741 / 595 | 97 / 226 / 106 | 108 / 0 |
| New setups · Earlier | 0.372 / 0.325 | 272 / 184 | 727 / 569 | 107 / 233 / 99 | 113 / 0 |
| New setups · Step cost | 0.357 / 0.307 | 258 / 180 | 720 / 587 | 96 / 198 / 98 | 117 / 0 |
| New setups with image loss · Gap cost | 0.329 / 0.284 | 249 / 167 | 751 / 588 | 82 / 206 / 98 | 107 / 0 |
| New setups with image loss · Earlier | 0.344 / 0.303 | 258 / 171 | 745 / 568 | 85 / 201 / 84 | 115 / 0 |
| New setups with image loss · Step cost | 0.332 / 0.288 | 246 / 167 | 735 / 582 | 89 / 172 / 87 | 111 / 0 |

## Verification and reproduction

The [accelerated field](../../scripts/continual/stop_margin137_train.py) reproduced CL2130 at zero correction. The training checks reissued 2,283 active steps before fitting and 999 on fitted weights. [Independent scalar reissue](../../scripts/continual/stop_margin137_score.py) checked 145,130 public decisions, effects on feedback, optical memory, grades and movement on 2,613 rolling paths. All four historical earlier controls matched the prior archives. The three interrupted controls had 39,236 hold branches, counting repeated identical states for their respective arms. All 15 tests passed. The [viewer](../../scripts/continual/stop_margin137_view.py) was checked in offline desktop and phone layouts.

Total 516.04 process CPU seconds including the stopped pilot, selection, screening and checks. Of these, 162.67 generated the measured-clock runs and 95.99 audited and stressed them. Timers exclude external compilation, some setup and serialization, the viewer and development tests. All data are development evidence in simulation. No live settings, protected trials or independent physical validation.

From the repository root in the development environment, retain the protocol files and previous pinned artifacts, including the public physical branch object. To repeat training use a separate checkout without the two acquired archives. With them present training modules recheck the saved dependencies and choices. The measured-clock modules regenerate and compare existing records, ignoring process times.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
export PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src:/workspace/scratch/cl709/cv
for module in train bounded screen panel score view
do
  taskset -c 2 .venv/bin/python -m scripts.continual.stop_margin137_${module}
done
taskset -c 2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_stop_margin137.py
taskset -c 2 sha256sum --quiet -c artifacts/cl2137_stop_margin/files.sha256
```
