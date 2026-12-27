# CL1740 · What survives when the table stroke runs backwards?

**Keep the evidence for body calibration.** Learning from the same arm cut five-read prediction error by 44.4% in the original order and 43.7% with the signed changes in reverse order. Both gained four powered lifts on first offers. All four came from a single launch repeated on two simulated arms. Rapid measured turns rose from 81 to 88 in both cases. Keep the existing player.

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/stroke_order.py) · [Tests](../../tests/test_stroke_order.py) · [Receipts and results](results.json.gz) · [Hashes](files.sha256)

## What the control preserves

Start with [CL1702](../cl1702_transfer_impulses/README.md). Apply its 17 scaled table segments across four setups, one even-index CL641 game per setup. Halve each of the 16 signed pitch increments with nearest-even rounding. Apply the vectors in forward or reverse order from rest, then hold the final reference for 15 writes. Fresh simulated encoder readings follow each sequence. This is additional experience on the new arm. The controller gets commands and rounded pitch observations only for calibration.

Reversal preserves each segment's command budget, set of simultaneous joint changes, endpoint, path length and power spectrum. Each lag product in the eight-tap fit retains its sum because the held suffix covers all lags. The two input Gram matrices matched exactly in every segment and incoming covariance matched in every block. Reversal changes intermediate positions, and encoder rounding or disturbances can still change the fit. Largest absolute reference was 18 counts forward and 23 reversed. Reversing the original full-size changes would exceed the displacement or initial change limits on some segments, so the matched comparison uses half size throughout.

## Held-out table motion

Mean absolute encoder increment error in counts over **first five / all 16** active reads. Average joints and reads per segment, then segments per block, then 32 setup by arm blocks equally. Use the same nine full-size odd-game segments before and after six bounces with no probe updates. CL1702 excluded game 5 point 1 tick 314 for incomplete support. Last column counts blocks with worse error after bounce for the same two windows.

| Initial experience and update | Before | After | Worse blocks |
|---|---:|---:|---:|
| Population prior | .486 / .891 | .208 / .487 | 1 / 0 |
| Full-size CL1702 | .240 / .540 | .197 / .476 | 6 / 5 |
| Forward | .270 / .605 | .204 / .483 | 2 / 0 |
| Reversed | .274 / .609 | .205 / .487 | 2 / 0 |
| Other arm forward | .536 / .956 | .206 / .482 | 0 / 0 |
| Other arm reversed | .540 / .963 | .207 / .487 | 0 / 0 |
| Reset forward | .270 / .605 | .238 / .531 | 11 / 2 |
| Reset reversed | .274 / .609 | .241 / .539 | 9 / 2 |
| Frozen forward | .270 / .605 | .270 / .605 | 0 / 0 |
| Frozen reversed | .274 / .609 | .274 / .609 | 0 / 0 |

Reversed early error was 1.36% above forward, within the predeclared 5% screen. With any one setup or arm omitted, the smallest reductions against the prior were 41.5% forward and 40.5% reversed. Against the corresponding wrong arm, minima were 46.9% and 46.4%. Both pass the calibration screen. Early errors increased after bouncing on the same two blocks in both orders, setup 0 on BBB and setup 1 on BCA. Both orders improved over the 16-read window in every block. By this stage, the uncalibrated updating prior had nearly caught up.

## Mechanical outcomes

The practiced CL1680 bounce motor used each actor's own issued requests and encoder stream on 24 archived CL1693 camera histories, repeated with eight actuator assignments. Count consecutive powered lifts before expiry from contact two with speed above 50 mm/s and rise at least 45 mm. First sums over 32 first offers. High uses 50 mm and floor sums the lower count per offer at −10, 0 and +10 ms, keeping commands fixed. Turns count rapid reversals during the active pitch movement, measured then issued. Tail is maximum travel in degrees over the next 15 intervals. No actor reached three, four or eight powers.

| Actor | First | Later | Total | High | Floor | Reached 1 / 2 | Turns | Tail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Population prior | 24 | 115 | 139 | 130 | 135 | 105 / 34 | 81 / 78 | 2.528 |
| Full-size CL1702 | 28 | 116 | 144 | 134 | 137 | 108 / 36 | 90 / 81 | 2.528 |
| Forward | 28 | 116 | 144 | 135 | 140 | 108 / 36 | 88 / 79 | 2.528 |
| Reversed | 28 | 118 | 146 | 136 | 140 | 109 / 37 | 88 / 78 | 2.528 |
| Other arm forward | 19 | 119 | 138 | 128 | 130 | 104 / 34 | 77 / 77 | 2.581 |
| Other arm reversed | 21 | 117 | 138 | 128 | 130 | 104 / 34 | 73 / 78 | 2.581 |
| Reset forward | 28 | 108 | 136 | 128 | 131 | 100 / 36 | 94 / 82 | 3.021 |
| Reset reversed | 28 | 113 | 141 | 132 | 129 | 103 / 38 | 91 / 84 | 2.739 |
| Frozen forward | 26 | 113 | 139 | 130 | 130 | 101 / 38 | 95 / 75 | 3.134 |
| Frozen reversed | 26 | 114 | 140 | 129 | 127 | 101 / 39 | 96 / 75 | 2.845 |

* **Against the prior** forward gained five powers and reversed gained seven, with zero nominal losses. Both changed 169328 on ABC and ACB from zero to two, and 169329 on CCC from zero to one. Only reversed added a second lift on 169306 on BCA and an opening lift on 169311 on ACB. Reversed lost a timing minimum on 169310 on BBB. The two orders diverged on 97 of 192 command histories, always after the initial active write. Encoder prefixes matched through the first different decision.
* **By setup** total gains over the prior were 0, 0, 0, 5 forward and 1, 1, 0, 5 reversed. Omitting setup 3 erased first-offer gains in both orders. Omitting any one arm left at least two first-offer gains in each. Against the corresponding wrong arm, forward gained nine and lost three powers, reversed gained ten and lost two. Neither displaced an opening against the wrong arm.
* **During bounce** frozen held the incoming estimate throughout. Updating gained ten and lost five powers against frozen forward, gained twelve and lost six reversed, displacing one and two openings respectively. Reset restored the calibration at each offer, updating within the offer. Its final prediction uses the last offer's posterior. Continuous updating gained ten and lost two against reset forward, gained nine and lost four reversed, displacing zero and two openings respectively. The forward net gain over reset survived all single omissions. The reversed gain vanished when ACB was removed.

The chronology screen passed for calibration. First-offer concentration and extra measured turns fail the behavioral screen. These probes retain table-derived motion statistics and the bounce policy has prior bounce practice. The tests cannot establish how well unrelated motion or ordinary Ready suffices. They cover neither changed camera feedback nor table awards, new skill acquisition, physical limits or hardware play. Look for a first-offer benefit from unmodified Ready across independent releases with no added turns.

## Reproduction

Use the repository environment with OpenCV, EGL and C++. For generation use a separate copy with this study's results file absent and its protocol intact. Tests can use the published results directly. Run from repository root.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 1 .venv/bin/python -m scripts.continual.stroke_order
taskset -c 1 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_stroke_order.py
sha256sum -c artifacts/cl1740_stroke_order/files.sha256
```

The compressed report includes 50 input hashes. All original prior and full-size commands, lifts, turns and tails matched CL1702. Five tests include independent sequential updates, convolution on unseen probes, and reissuing both frozen histories with updates fully disabled. Generation took 5.03 CPU seconds and the complete tests 3.45. Including exploratory checks and an earlier test subset, approximately 11.99 CPU seconds.
