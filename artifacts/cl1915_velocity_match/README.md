# CL1915 · When the joints rise faster than the blade

**Keep the existing player.** The first lift on a softer simulated ball often failed while the arm was already moving quickly. On every active soft release, bending slowed the blade at that collision across all three [CL1909](../cl1909_motion_return/README.md) movements. The camera learned part of that difference. The first optical forecast put it at the wrong time.

[![Original, rigid and artificial impact on the softer ball](contact.png)](contact.png)

## What stopped the lift?

[Diagnostic plan](CONTACT.md) · [Collision intervention](../../scripts/continual/velocity_match_contact.py) · [Records](contact.json.gz) · [Summary](contact_summary.json)

After the two learning comparisons below, replay each actor's own original five-axis commands. Reproduce nominal contacts and all 26 timing grades on each of the 72 tapes. These are the same 24 releases on three actors. Each actor has 11 active softer offers out of 12, with 190907 inactive, and 12 active firmer offers.

At collision two, subtract the contribution of the two modeled blade modes to the face center's instantaneous normal velocity. Change only the normal speed used by the collision law and the speed test there. The first collision, second collision time, location and blade deflection match exactly. The sliding law still computes its Coulomb cap from the changed approach speed. The tangential surface velocity input stays fixed, and the tangential impulse could change if the cap binds. Allow the altered departure to change everything that follows in the contact simulation. **This is an artificial impulse experiment.** No available motor performs this intervention. Separately set both mode gains to zero for the entire tape or remove the recorded settling perturbation alone. The rigid comparison retains CL1909's packed initial face and nonzero mode states. The extra velocity bookkeeping starts with zero previous bending displacement on the first substep. It updates on each substep, long before the second collision. The rigid comparison therefore switches off further coupling from the packed start. It does not regenerate rigid preparation.

| Soft openings per 12 offers | Original | Change impact speed only | Rigid throughout | Remove settling |
|---|---:|---:|---:|---:|
| Base | 3 | 11 | 7 | 2 |
| Recent practice | 0 | 7 | 2 | 0 |
| Rehearsal | 1 | 10 | 4 | 0 |

On rehearsal, mean normal speed at the first eligible contact rose from 95.6 to 211.3 mm/s, mean rise from 34.8 to 51.3 mm. The impact intervention recovered nine of ten active opening failures. With the strongest history omitted the gain was still five. Minimum totals across the timing perturbations rose from 0 to 8 at 45 mm and from 0 to 5 at 50 mm. The fully rigid blade met the ball 13.94 ms earlier on average and reached 42.8 mm. On 190908 the original, rigid and impulse rises were 29.5, 40.5 and 51.7 mm. On 190915 even the artificial intervention reached only 42.4 mm.

**No soft pairs in any of these comparisons.** On the firmer response the impulse changed rehearsal openings 12 → 11 and pairs 3 → 2, losing two pairs and gaining one. Full rigidity cost all three pairs. The simulated bending sometimes aided lift on the firmer response. [Desk 58](../cl711_desk_cameras/README.md) supplied one observation for a single-mode fit. CL1909 uses four varied two-mode stress responses. The recorded motion cannot isolate grip, camera, servo and blade contributions. The magnitude, timing and even presence of these effects on a physical setup are unverified.

## What the encoders taught

[Original plan](PROTOCOL.md) · [Learner](../../scripts/continual/velocity_match.py) · [Reissue](../../scripts/continual/velocity_match_replay.py) · [Records](results.json.gz) · [Summary](summary.json)

Use the four rehearsal histories of six offers, preserving their order, with a new preparation before each offer. No extra probe. Both held controls stay inactive. Use the existing optical horizon, Ready estimate, pitch references and quantized encoders. An eight-tap ridge regression of pitch increments on issued changes carries earlier active responses. The prior is the current Ready fit, weighted by 64 squared counts. Reset between histories only. Each intervention learns from its own reissued motion. A separate prediction check teaches every estimator from identical unchanged movements.

On the 20 active later offers the carried fit reduced mean absolute error over the first five encoder increments to .464 count per read, vs .730 from Ready, .765 generic and .636 reversing joint associations. At the initial forecast's fractional read, interpolation gave .462 vs .815, 1.464 and 1.358. Both gains survived deleting any history. On the three active first offers the carried and Ready estimates coincide, with .779 and .686 errors for the two windows. These are response estimates given the realized actions.

At activation, fit a small smooth correction for six upward counts per read at the initial forecast. Constrain the sum of the raw corrections to zero and leave the live encoder feedback and all command constraints intact. This changes all 23 active tapes. On the soft releases the carried fit increases speed only to 100.2 mm/s and rise to 35.5 mm. It recovers no openings. The generic and wrong-joint gains both come on 190902 and both fail the individual movement checks.

## What the camera taught

[Follow-up plan](FACE.md) · [Face filter and projection](../../scripts/continual/velocity_match_face.py) · [Scorer](../../scripts/continual/velocity_match_follow.py) · [Records](follow.json.gz) · [Summary](follow_summary.json)

On completed unchanged releases, fit a 12-tap filter from [CL1881](../../scripts/continual/depth_practice.py) linearized encoder height to available side-camera face height, using [CL1904](../cl1904_shaft_clock/README.md) horizontal clock alignment. Start with a rigid prior. Carry it and the encoder fit within each history. All alternatives here receive the same earlier rehearsal records.

| Mean absolute speed error on 20 later active releases, mm/s | Initial optical horizon | Actual impact time supplied afterward |
|---|---:|---:|
| Generic joint response | 66.7 | 66.6 |
| Ready alone | 65.3 | 74.9 |
| Carried encoder fit | 73.3 | 75.4 |
| Plus learned face response | 88.4 | 32.2 |
| Reverse learned face correction | 187.9 | 131.7 |

At true impact the gain over the encoder fit survived omitting any history. The estimated speed correction alone predicted the signed bending contribution with 31.6 mm/s error vs 77.2 predicting zero and 131.1 reversed. At the forecast that error was 84.8. Across all active releases actual impact came on average 8.8 ms after forecast on soft and 40.9 ms after forecast on firm. These comparisons use issued action histories and evaluator times for diagnosis only. They do not establish an available early forecast.

For a mechanical check, project static rehearsal rates under approximate travel, braking, rate and slew constraints toward the desired velocities at the forecast and one read later. Reapply the original live feedback and integer bounds. With the camera fit the mean soft first speed and rise improved to 114.8 mm/s and 36.9 mm. At the following opportunity they fell from 200.2 to 161.3 mm/s and from 16.6 to 14.2 mm. Removing the displacement penalty preserved more of that later motion. Neither fit recovered a soft opening. Both lost two firmer pairs. The generic projection gained one soft opening and lost two firm pairs. Its rescue failed the movement checks.

## Movement and outcomes

All interventions above hold donor images, pan, roll and expiry fixed after divergence. The required two soft rescues for a fresh camera run did not occur. A power requires upward speed above 50 mm/s and at least 45 mm rise continuously from contact two until miss or expiry. Also grade 50 mm. Floors sum the minimum for each offer over 13 shifts through ±10 ms. All movements include the same simulated settling and five axes over matched active windows. Tail is mean travel over 500 ms after expiry with the last command held. No triples or longer runs.

| Movement | Powers 45 / 50 | Floors | Open / pair | Rapid issued / measured | Measured °/s | Measured jerk per speed | Tail ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rehearsal | 16 / 11 | 13 / 10 | 13 / 3 | 8 / 12 | 19.64 | 454 | .415 |
| Generic correction | 17 / 12 | 13 / 11 | 13 / 4 | 54 / 17 | 19.76 | 487 | .357 |
| Ready | 16 / 12 | 13 / 10 | 13 / 3 | 10 / 13 | 19.54 | 468 | .405 |
| Carried | 16 / 12 | 13 / 10 | 13 / 3 | 10 / 12 | 19.43 | 470 | .447 |
| Wrong joint | 17 / 12 | 13 / 11 | 13 / 4 | 25 / 19 | 19.63 | 479 | .383 |
| Opposite | 14 / 10 | 13 / 8 | 12 / 2 | 8 / 11 | 19.76 | 439 | .412 |
| Projected encoder | 15 / 12 | 12 / 10 | 13 / 2 | 8 / 10 | 19.71 | 458 | .372 |
| Projected face | 14 / 13 | 13 / 10 | 13 / 1 | 37 / 31 | 19.52 | 485 | .374 |
| Face without travel penalty | 14 / 12 | 13 / 11 | 13 / 1 | 13 / 12 | 19.55 | 473 | .355 |

Original and carried 45 mm totals by successive slot were 3, 2, 4, 2, 3, 2. Projected face gave 2, 2, 4, 2, 2, 2. Slots 3 and 5 began unannounced change and restoration. The next useful test is whether a public estimate of the next meeting can locate the velocity loss before the first reversal. Require improvement on both impact laws and preserve the following lift.

## Reproduction

[Tests](../../tests/test_velocity_match.py) · [Chart](../../scripts/continual/velocity_match_plot.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md), earlier dependencies and CL1909 records from the repository root. The three analytic runs took 8.22, 9.89 and 4.41 CPU seconds including subprocesses. Chart 1.01 seconds. Total 23.54 seconds using unrounded costs, excluding testing and inspection. No hardware, safety, launcher, player or sealed changes. This is a development diagnostic with prior bouncing practice.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
for module in replay follow contact plot
do
    taskset -c 3 .venv/bin/python -m scripts.continual.velocity_match_${module}
done
taskset -c 3 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_velocity_match.py
sha256sum -c artifacts/cl1915_velocity_match/files.sha256
```
