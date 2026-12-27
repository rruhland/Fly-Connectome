# CL1867 · What the arm remembers about the start of a movement

**Learning a repeatable disturbance reduced position error on every one of 144 simulated movements under a stable load.** After one movement it helped on a new task. After an unannounced arm change it helped again on restoration. Reversing the load made memory worse than resetting. Both issued and measured jerk rose. Keep the current players.

The [recorded arm](#earlier-recordings) had a different test. Predictions improved over the previous recursive model, but simply copying the previous movement got more third shoulder signs right. This study did not establish what caused that motion.

![Third shoulder increments in the eight recordings and independent position tracking with and without earlier experience](disturbance.png)

[Forecast protocol](PROTOCOL.md) · [Action protocol](ACTION.md) · [Brake correction](BRAKE.md) · [Movement comparison](movement.json) · [Forecast comparison](summary.json)

## New movements on changing arms

Each of 24 simulated pairs supplied six movements, switching A → B → A without announcing the change. Alternate withheld table requests with new motions toward random goals. Use A,A,B,B,A,A or A,A,A,B,B,A, counterbalancing the task order. The arm starts at rest before **eight supplied preparatory changes** from a separate held-out table segment, halved in cumulative amplitude. Keep the same physical state through the active movement. This supplies calibration through motion in simulation. The earlier physical recordings lack this history.

The simulation has three pitch joints at 30 Hz with independent delay, slack, speed limits, damping, gain and natural frequency. Two axes change speed class at B. In the main test add two more reads of command delay on B. At activation impose a hidden shift of 2–6 counts of either sign per joint in the dynamical equilibrium, persisting through the hold. Each body has its own fixed shift. The public records do not establish such a load on the operator's arm. This is a deliberately repeatable stress case.

**What counts as accurate?** The grader computes what the same arm would have measured under the original requests without the extra load. The actor never sees this alternative. The target tests disturbance rejection. It includes the arm's ordinary delays and tracking imperfections. Error is mean absolute encoder position difference in counts over joints and 31 intervals, comprising 16 active requests and a 15-interval hold. Each movement gets equal weight. One count is .0879°. These are tracking exercises without a ball.

| Loaded with extra B delay | n | Raw | Memory | Frozen | Reset | Latest | Pooled | No prep | Endpoint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| First use | 24 | 3.820 | 2.489 | 3.820 | 2.489 | 2.489 | 2.489 | 2.483 | 3.820 |
| Second task | 24 | 3.823 | 1.931 | 2.506 | 2.453 | 1.931 | 1.925 | 2.145 | 1.991 |
| First change | 24 | 4.065 | 2.693 | 4.096 | 2.703 | 2.693 | 3.027 | 2.911 | 4.209 |
| First restoration | 24 | 3.800 | 1.749 | 2.513 | 2.478 | 2.451 | 2.596 | 2.079 | 4.062 |
| Repeats | 72 | 3.921 | 1.953 | 2.409 | 2.594 | 1.986 | 2.154 | 2.281 | 2.029 |
| Table after restoration | 18 | 3.881 | 1.927 | 2.433 | 2.607 | 2.436 | 2.651 | 2.189 | 3.809 |
| All | 144 | 3.908 | **2.131** | 2.943 | 2.575 | 2.265 | 2.429 | 2.386 | 3.030 |

All estimates begin with a common prior from table practice. Raw executes the original bounded requests. Frozen reads the estimate at activation and still updates for later use. Reset drops previous movements. Latest keeps only the last selected response alongside a new one. Pooled forces all movements into one estimate. No prep starts estimation at activation despite the preceding physical motion. Endpoint subtracts the previous final encoder discrepancy. Using current encoder discrepancy instead scored 3.243 overall. Reversing the learned correction scored 5.744.

* Compared with reset, memory changed commands on 107 of 144 movements, including 81 at the first active write. On second tasks it changed all 24 vs reset, 17 on the first step. Full error fell on 101 of 144 and rose on five. At the two-count threshold it earned 60 successes vs 27 reset, 25 frozen and zero raw. It gained 33 vs reset and 35 vs frozen, with no displacements. Against endpoint it gained 32 and displaced eight.
* After omitting the most favorable history separately, the repeat benefit was .626 count vs reset and .042 vs endpoint. Restoration kept .670 vs latest. The overall benefit vs frozen stayed at least .790. The first change advantage vs reset **reversed to −.008**. At the second task the benefit vs endpoint also reversed to −.005.
* Active error improved 3.801 → 2.545 vs raw. The first five improved 3.288 → 2.989. The largest difference was in the hold, 4.023 → 1.690. Table movements averaged 3.908 → 2.227, other requests 3.908 → 2.036. Five complete nominal command tapes also appeared in the forecast experiment. The bodies and histories were new. Excluding those tapes left 139, scoring 2.137 vs 3.917 raw, 2.580 reset and 2.968 frozen.

## How earlier experience enters the action

[Estimator](../../scripts/continual/body_surprise.py) · [Direct joint readout](../../scripts/continual/body_surprise_action.py)

One linear model per joint estimates the next encoder increment from the last eight issued changes. A second set of eight coefficients represents additional movement at the first eight active intervals, with a separate value per interval. It can represent a repeated transient without expecting it to recur after every subsequent command. This assumes the activation boundary matters. It cannot separate loading, initial velocity or coupled motion from any other repeatable feature of these starts.

Use [CL1849](../cl1849_response_library/README.md)'s 256 table-practiced responses, plus versions shifted later by one or two reads, to set the impulse mean and covariance. Keep 50% on the originals, 25% each on the shifts, with a .05 standard deviation floor added in quadrature. Onset coefficients start at zero with one count of standard deviation and allow .5 count of additional drift each movement. Update the two sets of coefficients and their covariance together using recursive least squares with .75 count observation noise.

At each movement try a new response alongside up to eight stored ones, extending [CL1711](../cl1711_predictive_switch/README.md). Initial probability mass is .30 new, .40 on the latest selection and .30 distributed equally over all earlier responses including that selection. With no memory start fresh. Each receipt changes these probabilities using a Student likelihood with four degrees of freedom, calculated from the prediction and uncertainty **before** updating. Carry the command history and probability across the preparation boundary. Average predictions over the hypotheses. At movement end keep the highest probability update and leave the others intact. Discard the least recently selected if necessary. No task or body labels, gradients, action search or oracle outcomes enter the learner.

Estimate the displacement due to the disturbance by summing the eight onset coefficients and clipping to ±4 counts. For each joint add half the outstanding difference between cumulative request and issued position after subtracting this estimate. Suppress corrections against the requested direction. Round and bound the step. Preserve travel within 34 counts of both origins, speed eight per read, change of step four, and the [CL1854](../cl1854_body_practice/README.md) cumulative squared-speed bound including necessary braking. A zero request requires minimum braking. Each actor sees its own subsequent receipts.

The [first attempt](BRAKE.md) stopped before scoring when a nonzero braking change on the bounded reference was taken as continued demand. The rerun supplied the **current** hold request as well as the bounded change. Every actor took only the required brake, with zero further writes beyond that change. The first study measures forecasts under fixed commands. The separate movement study has new arms and independently executed actions.

## What fails when the load changes?

Before the first active request on repeat movements the estimated disturbance had the correct sign on **215/216 joint comparisons** with steady loading. Reverse the hidden load on each use of a body and only **3/216** were correct. The signs are a [retrospective check](audit.json) using the simulator's hidden load only for grading. Before activation its direction is unobservable on a new body. At the first change 37/72 signs agreed under stable loading.

| Tracking, all 144 movements per panel | Raw | Memory | Frozen | Reset | Latest |
|---|---:|---:|---:|---:|---:|
| Ordinary, no load | 0 | .195 | .046 | .197 | .206 |
| Extra delay on B, no load | 0 | .233 | .064 | .255 | .241 |
| Extra delay, stable load | 3.908 | 2.131 | 2.943 | 2.575 | 2.265 |
| Extra delay, reversing load | 3.906 | 2.932 | 4.537 | 2.579 | 2.855 |

With no added load the raw commands define the target. Memory imposes an unnecessary cost. With reversing load, second task error was 2.922 vs 2.414 reset and restoration 2.925 vs 2.500 latest. Memory displaced 15 two-count wins vs reset, gaining none. The extra panels reuse the same bodies and nominal requests. The four versions of a movement are dependent.

## Movement quality

The speed budget held on every prefix. Every integer receipt was independently reproduced by a separate sequential plant replay. Use of the same dynamical equations checks implementation, without validating physical realism. Continuous motion below is for grading only, in the combined stable case. Speed is RMS °/s, jerk divided by speed is in s⁻², turns are totals, travel is mean maximum cumulative distance on any one joint over the 500 ms hold, in counts. Overshoot measures excursion outside the start-to-end range. Rapid means another reversal within three reads, ignoring intervals below or equal to 3°/s while retaining time.

| Signal | Speed | Jerk / speed | Turns | Rapid | Travel | Overshoot | Settling ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw issued | 10.833 | 763 | 572 | 19 | 1.347 | 0 | 14.8 |
| Memory issued | 10.588 | 783 | 564 | 20 | 1.340 | 0 | 14.8 |
| Raw measured | 9.576 | 396 | 602 | 3 | 17.009 | 1.667 | 254.9 |
| Memory measured | 9.343 | 400 | 602 | 2 | 16.864 | 1.649 | 253.9 |

Settling means remaining within half a count of the last observed position. Worst hold travel changed 53.737 → 52.080 counts and average travel after 100 ms changed 7.595 → 7.556. Active measured velocity error rose 1.361 → 1.538°/s. The issued rapid turns and both jerk scores fail the movement screen. The position gains do not certify stillness or motion quality.

## Earlier recordings

Use [Desk 65 public readings](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv), 41–58 in order. Grade absolute change errors on the first five decisions averaged over the three pitch joints. Two reads assume the latest request holds but grade actual subsequent motion. One count is 360/4096°. Times between reads vary. No preparation, changed actions or unobserved terminal receipts. The recordings are development evidence.

| Predictor | 41 | 42–50 | 51–58 | Two reads on 51–58 | Third shoulder ≥+.5 |
|---|---:|---:|---:|---:|---:|
| Memory | 2.416 | .810 | .838 | 1.510 | 6/8 |
| No onset | 2.425 | .901 | .990 | 1.739 | 0/8 |
| Pooled | 2.416 | .857 | .849 | 1.516 | 7/8 |
| CL1849 carry | 2.973 | 1.281 | 1.234 | 2.304 | 0/8 |
| CL1849 recursive | 3.252 | .896 | .966 | 1.722 | 0/8 |
| CL1860 free | 3.593 | .804 | .894 | 1.736 | 0/8 |
| Copy previous by index | 3.400 | 2.059 | 1.492 | 3.383 | 7/8 |

The third shoulder increment was +1 in all eight later recordings. Memory missed 51 and 55 at the half-count threshold. Its mean error there was .35 vs .125 copying, failing the sign criterion. Using only the first write with no further commands, just two third and three fourth cumulative predictions reached +.5. The apparent success requires later observations. Average early error beat recursive by 13%, with at least .097 count advantage after any one omission. [CL1860](../cl1860_desk_transfer/README.md)'s free fit still had lower wrist error, .901 vs .942. A narrow prior scored .829 overall and generic training .838. There is little evidence of table-specific benefit.

The [forecast panel](results.json.gz) used 24 other pairs and the same assessment order. In combined conditions early one-read error on a new B was 1.164 vs 1.845 pooling, 1.431 skipping preparation, 1.138 resetting and 1.019 continuing current speed. Repeat error was .549 vs 1.067 resetting. Restoration was .541 vs 1.120 latest. On unloaded arms without added delay, omitting the onset term improved .494 → .435. Reversing loads worsened repeats to 1.239 vs 1.049 reset. Prior probabilities alone cannot establish when loading changes.

**Decision.** Keep the prediction and disturbance-rejection result. Test whether current evidence can override stored load independently of the arm's command delays. Require smoother motion, preserved performance under irregular disturbances, and improved actual play before considering control changes. No ball contacts, hardware tests, live changes, qualification or sealed releases here.

## Reproduction

[Trials](../../scripts/continual/body_surprise_trials.py) · [Forecast scoring](../../scripts/continual/body_surprise_score.py) · [Execution](../../scripts/continual/body_surprise_play.py) · [Movement scoring](../../scripts/continual/body_surprise_results.py) · [Action traces](play.json.gz) · [Tests](../../tests/test_body_surprise.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and pinned public Git object. In a separate copy with generated outputs absent, add `--record` to each study invocation in order. Preserve the three Markdown plans. Writers refuse replacement. Verify existing outputs from the repository root with

```sh
sha256sum --quiet -c artifacts/cl1867_body_surprise/files.sha256
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
for part in trials score play results audit plot
do
  taskset -c 2 .venv/bin/python -B -m "scripts.continual.body_surprise_$part"
done
taskset -c 2 .venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_body_surprise.py tests/test_body_practice.py tests/test_response_library.py
```

16 new and 14 related tests passed. All six outputs reproduced byte for byte after decompression. Recordings, verification and targeted tests used 248.38 CPU seconds on one worker, excluding development checks and the aborted brake run.
