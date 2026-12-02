# TT344 — learn the joint response, then control the endpoint

The learned controller cut actual median terminal joint-rate error by 44% relative to the best original controller. It did **not** meet the predeclared improvement in joint position. This is a mixed result on TT339's eight original endpoints, not evidence of better table tennis or of transfer to new physical trajectories. No TT340 intervention was run under TT344.

Direct inverse learning in TT339 asked different demonstrations with the same future endpoint to disclose the same first command, even when different commands would work. TT344 instead fits the measured next encoder rate from current position, rate, reference error, issued control and previous control. The joint models are pose-conditioned, trained by ridge regression without an exact plant model. The all-transition model gets 12,106 transitions across 21 releases, including rests and misses. The paid-only model gets 5,663 from 13 and uses the same inputs, features, and release weighting. Its mask comes from the original public scoring intervals. No released trajectory in this fit is reused in the physical assessment. [Fit receipt](fit.json) · [Model](forward-model.npz)

At each control clock, the controller computes a local affine map from a nine-control sequence (shortening as the endpoint approaches) to terminal position and rate. It uses bounded least squares with the real rate and accumulated reference rails, penalizing motion magnitude and successive command changes. Only the next action executes, then current encoders are used to replan. Ball state, optical target reconstruction, future encoders other than the supplied endpoint, and the physical twin are absent from the learner/controller. The native arena is still used to measure actual effects. This deliberately grants the two learners and the servo the same archived *achieved joint target* and time budget. It does not find a target from an incoming ball. [Sealed protocol](protocol.json)

Nine-control factual rollout prediction passed the first gate. Across eight fit-disjoint TT339 targets the all-transition forecast median actual-component RMS errors were .0529 rad and .814 rad/s, versus .0543/.890 for paid-only and .290/2.516 for no acceleration. That first gate only tests prediction under the original factual inputs. [Forecast receipt](forecast.json)

| Controller | Median endpoint position RMS, rad | Median terminal rate RMS, rad/s | Median combined error |
|---|---:|---:|---:|
| TT339 all-transition inverse | .02952 | 1.227 | 2.370 |
| TT339 paid-only inverse | .03506 | .961 | 2.366 |
| Position servo | .02381 | 1.487 | 2.742 |
| Last-control persistence | .11336 | 1.422 | 4.757 |
| Forward response, all transitions | .02348 | .542 | 1.551 |
| Forward response, paid only | .02378 | .613 | 1.356 |

Combined error is position RMS divided by .04 plus rate RMS divided by .70, before taking the median. The all-transition controller won combined against all four old roles on 8815, 3064, 5808, 5169 and 8220. On 5442 it improved position but was slower to realize the terminal rate than the all-transition inverse (.623 vs .334). On 7397 it lost both metrics to the plain servo (.0205/1.200 vs .0130/1.025). On 11555 it lost combined to the paid inverse despite tighter position. The paid forward fit had a lower combined median than the full forward fit. The data do not establish that all-transition acquisition is generally better than paid-only acquisition.

All eight endpoints and all 56 physical branches reached their deadlines. TT341 shares one exact native prefix across serial roles per start. Every original signed action and resulting encoder sample matched the TT339 archive on its five unchanged roles (40 matches), and issuing the actual original tape hit the archival target and rate exactly on all eight. Each branch started on the same checked native state. Original physical controls were replayed, not re-estimated from a faster twin. The total of 56.95 CPU seconds and 57.86 wall seconds includes setup and all children. Prefix replay took 54.79 CPU seconds. The all and paid optimizers used 7.76 and 6.82 ms p95 CPU per clock (72 controls each), excluding the native step and camera policy. [Aggregate](retro-results.json) · [Per-start physical receipts](retro/)

The frozen advancement rule required at least 10% lower median *both* position and rate error than the best original reference in each measure and at least five combined wins. Position improved just 1.39%, while rate improved 43.6%. The fresh stage was not opened. All eight independent TT340 ordinary releases had a usable achieved target sealed by a deterministic public-window draw before the first treatment. They remain unmeasured by TT344. The improved rate is a process finding, not a licensing decision for a new policy.

From the planned workspace, use the opt-in headless single-thread native worker and its versioned dependencies. The CLI verifies the sealed source and artifact pins before using existing measured receipts.

```sh
export PYTHONPATH=.:src MUJOCO_GL=disable
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt344_endpoint_mpc run
```
