# CL1801 · Recovering travel between powered lifts

**Keep the ordinary player.** A learned rhythmic rate command recovered joint travel and produced runs of four on four of 64 development drops. Each panel also lost four existing repeats. The timing minima and measured rapid turns failed the [predeclared screen](PROTOCOL.md). No new camera trial or hardware run.

On one of 160 earlier offers the new motion gave five 50 mm powers with no measured rapid turns. Freezing the online joint response estimate gave five too. The height fell with each lift. This is evidence that the available commands can help on a particular trajectory. It does not establish sustained bouncing or a benefit from online learning.

![Comparison of command travel, measured pitch and paddle speed for a gain and loss](motion.svg)

The left example is an exploratory archived offer. On 174902 the five rises were 161, 137, 117, 98 and 72 mm, with paddle speeds .308, .170, .134, .106 and .094 m/s. The interval fell from 358 to 278 ms. At least four powers at 50 mm survived each of the 13 shifts. There were zero rapid pitch turns issued or measured, one issued turn on unchanged pan or roll, and zero measured across all five axes. Ordinary, ordinary fixed, learned, learned fixed, first clock and no recovery credit earned 3, 2, 5, 5, 2 and 3 powers. On 177002 the second powered opportunity rose 106 mm yet paddle speed was only .026 m/s, down from .186. A later faster strike cannot restore the streak. These two examples were selected after evaluation. Both also pass the later eight-read test.

## What the player could use

[CL1798](../cl1798_cycle_reserve/README.md) found little remaining command travel on several triples. The [readout](../../scripts/continual/cycle_feedback.py) retains the original response through the initial forecast. It can switch at the first original clock value at or below −0.5 reads with a revised optical request and the player's ratio above .71. This is an optical condition. It requires no evidence of a powered lift and can precede physical contact. Earlier joint commands stay identical for each matched arm observer.

Use the time and incoming speed of the currently delivered forecast. Estimate an equal-height flight period of 60 times the speed magnitude divided by 9.81, clipped to 6–12 exchanges at 30 Hz. Phase is elapsed time from the forecast encounter in periods. One learned linear readout per pitch axis combines two harmonics, period, the three-read estimate of body response, reference displacement, issued rate, position error and encoder change. It produces the requested incremental motion through [CL1608](../../scripts/continual/drive_loop.cpp). Each candidate gets its own simulated actuator response and rounded encoder. The body keeps learning by recursive least squares or stays fixed after Ready. The action weights are fixed throughout evaluation.

Keep pan and roll, delivered optics, forecast revisions and the stop window of each archived recording. Use the original 120 ms image-age check, cap, travel, acceleration and stop rules. Check ordinary commands, measured pitch and contacts against the practice and primary histories. Check the four unlaunched CL1770 holds separately for absent activation. No missed or prematurely stopped releases removed. After a changed command, the camera stream and its expiry belong to the recorded player. The responsive arm does not make these responsive camera tests. Hidden impact and surface data are used only for mechanical scoring, training credit and diagnostic breakdowns. No deployed player, table motor, launcher, release permission or safety changes.

## Fit and grading

Start with regularized regression on delivered increments. Practice on 80 known releases from CL1765, CL1774 and both CL1771 spins. Optimize only on the 52 that switch. Use 28 rounds of paired perturbations, eight elites and the same random draws for each reward, with no backpropagation. [Fit code](../../scripts/continual/cycle_feedback_fit.py) includes powered lifts, rises, margin, displaced wins, motion cost and 0 and ±10 ms release shifts. In one fit add 0.7 times the reduction in absolute drift between consecutive public forecast crossings, averaged over axes, commands and measured poses and divided by 12 counts. No recovery credit removes just this term. Switched practice powers went from 91 to 114 with the extra credit and 115 without it.

One power requires a rise ≥45 mm and paddle speed strictly above .05 m/s before expiry. Count consecutively starting at physical contact two. Heights omit the speed test. High uses 50 mm. Floor sums each drop's minimum powers over 13 uniformly spaced shifts in ±10 ms with the same commands. Depth lists drops reaching at least 1, 2, 3, 4 and 8 powers. Rapid turns are successive direction changes at most three reads apart on one axis, ignoring speeds ≤3°/s. The reported pitch counts sum shoulder, elbow and wrist. Compare windows from one read before active rate commands through the first stopped reading where available.

## Prespecified screen

CL1770 has 40 releases separate from fitting. CL1787 reuses 24 known intact histories on six quick configurations that motivated this work. These are development panels. “First” holds the first revised clock and period while retaining body feedback. “Fixed” holds the body estimate after Ready while retaining encoder feedback. No credit uses the other trained weights.

| Panel and motor | Powers | Heights | High | Floor | Depth | Rapid pitch issued / measured |
|---|---:|---:|---:|---:|---|---:|
| 1770 ordinary | 48 | 55 | 46 | 47 | 34 / 13 / 1 / 0 / 0 | 20 / 16 |
| Phase | 48 | 58 | 47 | 46 | 34 / 10 / 2 / 2 / 0 | 25 / 25 |
| First | 46 | 59 | 45 | 46 | 34 / 9 / 2 / 1 / 0 | 22 / 32 |
| No credit | 51 | 58 | 50 | 50 | 34 / 12 / 4 / 1 / 0 | 37 / 29 |
| Ordinary fixed | 49 | 56 | 47 | 48 | 34 / 13 / 2 / 0 / 0 | 19 / 22 |
| Phase fixed | 50 | 58 | 49 | 47 | 34 / 11 / 4 / 1 / 0 | 32 / 26 |
| 1787 ordinary | 40 | 41 | 36 | 39 | 22 / 15 / 3 / 0 / 0 | 26 / 27 |
| Phase | 40 | 40 | 35 | 36 | 22 / 11 / 5 / 2 / 0 | 59 / 52 |
| First | 40 | 42 | 36 | 37 | 22 / 10 / 5 / 3 / 0 | 54 / 44 |
| No credit | 39 | 41 | 33 | 35 | 22 / 12 / 4 / 1 / 0 | 68 / 71 |
| Ordinary fixed | 39 | 39 | 38 | 39 | 22 / 14 / 3 / 0 / 0 | 18 / 24 |
| Phase fixed | 36 | 40 | 34 | 34 | 22 / 8 / 4 / 2 / 0 | 55 / 56 |

Phase changed commands on 21/40 and 13/24 releases. On each panel it gained four powers and displaced four, all from pairs to singles. No opening lost. Removing the largest gain yields −2 and −1. Medians stayed one and fell from two to one respectively. At 50 mm the summed timing minima changed from 45 to 45 and 33 to 32. Body updating cost two powers on one panel and gained four on the other. No consistent advantage over the no-credit motor or the first clock.

Mean absolute pitch changes between consecutive public forecast crossings fell from 15.4 to 9.8 issued and 13.3 to 10.3 measured counts over 65 transitions on CL1770. On CL1787 they fell from 13.4 to 9.2 and 10.7 to 9.0 over 51. At paired consecutive powered impacts the corresponding numbers were 26.0 to 11.9 and 12.0 to 8.5 on ten common transitions of 14 available for each player. On CL1787 they were 22.4 to 10.4 and 8.8 to 6.2 on 14 of 18 each. Impact states take the last read strictly before contact. These comparisons condition on shared success.

All four fourths occurred at .78. Immediately before the fourth powered lift each of the three issued pitch axes had at least 14, 8, 15 and 16 counts remaining respectively on 177029, 177041, 178410 and 178411. The second and fourth examples retained four at all 13 shifts. All four next contacts had negative paddle speed and rose less than 45 mm. One came after expiry. Restored command travel alone did not keep the racket moving up at the right time.

### Motion costs

Whole-arm metrics use the existing [motion definitions](../../scripts/continual/motion_quality.py). Speed and jerk divided by speed are duration-weighted averages of active-window values, in degrees per second and inverse seconds squared. Reversals include all five axes. Peak tail is the largest measured travel in degrees over at most 15 intervals from the first stopped reading. There were 33 and 19 complete tails respectively. Truncated recordings do not establish settling.

| Panel and motor | Measured windows | Reversals issued / measured | Speed issued / measured | Normalized jerk issued / measured | Peak tail |
|---|---:|---:|---:|---:|---:|
| 1770 ordinary | 38 | 443 / 402 | 24.0 / 19.2 | 543 / 473 | 2.25 |
| Phase | 38 | 532 / 469 | 25.0 / 19.9 | 576 / 491 | 2.96 |
| 1787 ordinary | 24 | 293 / 284 | 24.9 / 20.5 | 521 / 490 | 1.56 |
| Phase | 24 | 389 / 361 | 24.3 / 20.1 | 612 / 552 | 2.22 |

## Exploratory tests

On .62 drops the inherited ratio condition switched on 2/20 CL1770 and 7/16 CL1787, adding eight and 18 measured rapid pitch turns. The [eight-read test](PERIOD.md) retained the original motor whenever the latest speed at the first switch implied a flight shorter than eight reads. No other threshold tested. This retained every weak-surface offer across all three panels. On CL1770 powers, floor and measured rapid pitch turns became 49, 47 and 14. On CL1787 they became 44, 42 and 34. The CL1770 gain disappears if the biggest gain is excluded. All three lost pairs here cleared the height requirement but missed the speed threshold.

An additional 160 CL1755 archived offers used CL1756's table-conditioned reset for each offer, with repeated setups. Both updated and fixed ordinary pitch commands and 45 and 50 mm shifted scores reproduced the published reissues. The original optical owners may have used other joint memories. These offers were collected earlier and cannot validate online transfer.

| Motor on 160 | Powers | Heights | High | Floor | Depth | Rapid pitch issued / measured |
|---|---:|---:|---:|---:|---|---:|
| Ordinary | 198 | 225 | 181 | 171 | 141 / 50 / 7 / 0 / 0 | 96 / 87 |
| Phase | 206 | 243 | 189 | 168 | 141 / 45 / 15 / 4 / 0 | 199 / 149 |
| Phase with gate | 204 | 240 | 187 | 166 | 141 / 46 / 14 / 2 / 0 | 146 / 125 |
| First with gate | 199 | 240 | 182 | 155 | 141 / 42 / 12 / 3 / 0 | 85 / 86 |
| No credit with gate | 205 | 242 | 188 | 170 | 141 / 48 / 14 / 2 / 0 | 175 / 122 |
| Ordinary fixed | 195 | 223 | 179 | 165 | 140 / 49 / 6 / 0 / 0 | 89 / 101 |
| Phase fixed with gate | 198 | 236 | 182 | 160 | 140 / 42 / 12 / 3 / 0 | 154 / 127 |

The gate kept 70 of 82 switches. Gated phase gained 14 and lost eight powers, retained all openings and had no effect on 81 powers on 80 weak offers. Of eight lost repeats, six still cleared height with too little speed. Two lacked a next contact in time. On the 40 first offers the score stayed 47, with floor 41 to 39 and measured rapid turns 17 to 24. All six net powers came on later offers. The joint memory had reset between offers. No evidence here for learning across offers. Over 49 shared consecutive powered transitions of 57 ordinary and 63 gated, issued change fell from 21.9 to 10.4 counts and measured from 10.8 to 7.0. The measured whole-arm reversal count grew from 1,585 to 1,845 and normalized jerk from 492 to 515. Median powers stayed one. The 50 mm timing floor fell from 166 to 161.

The [last clock comparison](CLOCK.md) kept the gate and trained recovery weights. Each cell lists powers / timing floor / rapid measured pitch turns. Free run starts at the switch and incorporates the latest revision available then. First uses the earliest revised forecast. Reset keeps that initial period but accepts revised arrival times. The filters correct one quarter of the shortest phase error per read.

| Clock | CL1770 | CL1787 | Earlier 160 |
|---|---:|---:|---:|
| Ordinary | 48 / 47 / 16 | 40 / 39 / 27 | 198 / 171 / 87 |
| Phase | 49 / 47 / 14 | 44 / 42 / 34 | 204 / 166 / 125 |
| Free run | 51 / 50 / 18 | 47 / 43 / 30 | 200 / 159 / 81 |
| Reset | 51 / 49 / 17 | 44 / 43 / 33 | 201 / 164 / 135 |
| Filter both | 51 / 49 / 16 | 45 / 43 / 34 | 204 / 164 / 139 |
| Filter with constant period | 51 / 49 / 17 | 44 / 43 / 31 | 204 / 166 / 115 |

Free run earned five nominal 50 mm powers on 178410 and 178411. Its apparent advantage on these quick configurations did not survive the larger screen. Every clock lost timing minima there. Stop here.

## What would change this decision

Before another responsive-camera run, test whether retaining **current lift speed** while restoring **next lift travel** is mechanically possible on the six gated speed losses and the successful fourths. A small diagnostic could constrain the present contact's speed across the full timing window while seeking greater travel at the following public cue under unchanged turn limits. Treat any physical lookahead strictly as an offline bound. Only if feasible, try predicting that reserve from public encoder history and optical uncertainty. Require repeated gains without displaced powers, excess turns or reduced minima in separate development histories. The present films give no evidence for table retention, live camera transfer or safe physical operation.

## Reproduction

Use the repository environment with NumPy, SciPy, pytest, C++17 and the existing OpenCV dependency of the historical evaluator. The public readout, clock transforms, plot and ten tests also import without OpenCV. Run from repository root. Data writers use exclusive creation. For recomputation use an isolated copy with the protocol files and existing source histories but without the four generated JSON outputs.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 2 .venv/bin/python -m scripts.continual.cycle_feedback_fit
taskset -c 2 .venv/bin/python -m scripts.continual.cycle_feedback_score
taskset -c 2 .venv/bin/python -m scripts.continual.cycle_feedback_period
taskset -c 2 .venv/bin/python -m scripts.continual.cycle_feedback_clock
taskset -c 2 .venv/bin/python -m scripts.continual.cycle_feedback_plot
taskset -c 2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_cycle_feedback.py
sha256sum --check artifacts/cl1801_cycle_feedback/files.sha256
```

[Fit](fit.json), [primary results](results.json.gz), [period results](period.json.gz) and [clock results](clock.json.gz) include input SHA-256 pins and process plus child CPU seconds. Recorded runs used 107.00, 11.53, 10.30 and 14.75 seconds respectively, 143.58 total on CPU 2. A separate first execution of the two exploratory runs used 24.25 more seconds. After moving simulator imports out of the reusable timing functions and checking the historical reset prefix, both reproduced every non-timing, non-pin field exactly. Setup checks and tests are additional. Compare scientific fields on rerun because CPU readings and dependent pins change. Ten [tests](../../tests/test_cycle_feedback.py) passed. They include an independent simulation of measured joint positions and a reconstruction of 1,332 active CL1787 writes using the public forecast prefix, rounded encoders, recorded body estimates and inherited motion limits. The [manifest](files.sha256) checks the delivered files.
