# CL1851 · Following a new movement with an unfamiliar arm

**Earlier error fell from 1.746 to 1.639 encoder counts, then the benefit disappeared.** The learner reduced average jerk per speed on the simulated arm from 378 to 365 s⁻². Its commands made 26 rapid turns vs nine without shaping. Position tracking got worse when the arm changed. Keep the result as a diagnostic.

## A separate skill

Use the response library trained on small table requests in [CL1849](../cl1849_response_library/README.md). The new objective is to track a stream of joint requests with the response of the nominal practice arm. No bouncing or camera score is involved. A fixed nominal response defines the desired movement. The actor receives only the current requested increment and public pitch observations, with earlier requests and issued commands. No access to upcoming targets, task IDs, simulator parameters, measured future motion or gradients.

There are 24 new histories, six movements each. As in [CL1850](../cl1850_ready_posterior/README.md), each new movement includes a separate preparation on the current simulated body. A,A,B,B,A,A are the body identities. Present held-out table requests on one, four and five and new random-goal requests on two, three and six. The actor starts settled at relative zero after each preparation. A trial has 16 active requests and 15 samples of constant reference. These are independent tracking exercises on a familiar simulation family. The references are three-axis movements with a perfect stream of requests. No physical transfer is implied.

Use the expected response under the current posterior to compute [CL1848](../cl1848_response_shape_play/README.md)'s causal rate filter. Recompute coefficients each read. Add .10 times the difference between previous cumulative reference and previous issued position, then bound the command relative to the last issued increment and position. This feedback is about command execution. The posterior learns separately from measured motion. Each variant gets its own new measurements. Frozen retains the model inferred at preparation for the readout during active movement and still learns for future movements.

## Did the benefit persist?

Mean absolute position error against the nominal response to the same raw request. Counts averaged over three axes, all samples, then movements. Repeats include a change of task on the same arm. First five averages over all movements.

| Role | First five | Initial | Switch | Return | Repeats | All | Final sample |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unshaped | 1.746 | 2.265 | 2.570 | 2.137 | 2.406 | 2.365 | 1.601 |
| Full | 1.639 | 2.267 | 2.654 | 2.083 | 2.400 | 2.367 | 1.711 |
| No preparation | 1.806 | 2.332 | 2.687 | 2.163 | 2.414 | 2.404 | 1.781 |
| No earlier movements | 1.718 | 2.267 | 2.591 | 2.095 | 2.428 | 2.373 | 1.699 |
| Latest only | 1.648 | 2.267 | 2.662 | 2.092 | 2.399 | 2.370 | 1.717 |
| Frozen readout | 1.626 | 2.289 | 2.673 | 2.113 | 2.431 | 2.395 | 1.737 |
| Fixed mean | 1.755 | 2.350 | 2.680 | 2.257 | 2.507 | 2.468 | 1.858 |
| Narrow | 1.746 | 2.265 | 2.570 | 2.137 | 2.406 | 2.365 | 1.601 |
| Generic | 1.648 | 2.277 | 2.661 | 2.121 | 2.417 | 2.385 | 1.727 |

On repeats the full learner beat forgetting by .028 and skipping preparation by .014 on average. The minimum advantages omitting one history were .019 and .003. The unshaped comparison reversed to −.013. On return the gain over unshaped stayed positive with one omission but the gain over latest did not. On the changed arm the learner won four, tied 13 and lost seven of the 24 paired histories against resetting. There is no reliable overall accuracy advantage.

## Did the arm move more smoothly?

RMS pitch speed in degrees per second, RMS jerk divided by RMS speed in s⁻². Average per trial, including requested holds. Count a rapid turn when a second reversal follows within three reads on the same axis, skipping speeds at or below 3°/s while keeping elapsed time. The measured comparison uses continuous simulated positions for grading. The learner sees integer counts.

| Signal | Unshaped speed | Full speed | Unshaped jerk / speed | Full jerk / speed | Rapid turns |
|---|---:|---:|---:|---:|---:|
| Commands | 10.80 | 10.65 | 773 | 834 | 9 → 26 |
| Simulated motion | 8.81 | 8.61 | 378 | 365 | 2 → 1 |

63 of 144 raw references require adjustment by the unshaped actuator's limits. Every executed stream stayed within 34 counts travel, eight counts per read and four counts change of step. Verified all 1,296 executed encoder trajectories against a second replay. Despite the request holding position, full continued issuing corrections beyond the first hold read on 120 of 144 movements. Unshaped did so on zero. Inertial filtering can hide a poorly behaved command stream. The hold behavior needs improvement before considering a practical application.

[Scoring code](../../scripts/continual/body_tracking_score.py) · [Boundary and clock review](HOLD.md). The elapsed-time correction reproduced every command, measurement and position error exactly. Retain both Markdown files for regeneration.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/body_tracking.py) · [Tests](../../tests/test_body_tracking.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.body_tracking_score
.venv/bin/python -m pytest -q tests/test_body_tracking.py
```
