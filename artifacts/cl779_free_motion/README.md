# CL779 · Lower jerk and less post-command travel came with fewer sustained strikes

[Protocol](PROTOCOL.md) · [Training](../../scripts/continual/free_motion_fit.py) · [Training scores](fit.json) · [Direct actor](../../scripts/continual/free_motion.cjs) · [Runner](../../scripts/continual/free_motion.py) · [Audit](../../scripts/continual/free_motion_score.py) · [Results](results.json)

**Stop this inverse.** On 16 paired starts the new actor increased the second impact speed by a median paired 47 mm/s and rise by 9 mm. Using it for the opening gained one sequence through fourth and lost one. Using it throughout gained one and displaced five. The latter met the motion criteria and ended near Ready more often but finished with six fewer active contacts. No active hit in any variant rose into the 140–180 mm band. All offers activated and all second strikes were active. No early writes.

| Controller | Active 2+3 / 2–4 | Active hits | Settled / edge | Terminal near Ready | Full writes | Reversals/s | Measured jerk / speed s⁻² | Path after expiry ° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CL761 gradual | 11 / 7 | 37 | 10 / 6 | 2 | 433 | 17.10 | 690 | 1.58 |
| Opening only | 11 / 7 | 37 | 12 / 4 | 3 | 409 | 16.48 | 621 | 1.53 |
| Throughout | 11 / 3 | 31 | 8 / 8 | 8 | 216 | 17.78 | 548 | 1.00 |

Motion statistics use all five joints. Median measured speed was 15.67, 16.63 and 16.10°/s. The jerk comparison is normalized by speed but the actual speeds differ. The unchanged controller reached a median 164 mm/s on impact three, versus 134 and 141. The first variant used 138 learned actions in 508 requested decisions. It includes revised opening estimates until the next provisional flight cue or a forecast jump over three reads. Throughout used 484 of 484. The two interventions produced identical first and second hits on every release. The safety and release wrapper still handles missing requests.

## What transferred

Use mean encoder and blade filters from [CL770](../cl770_response_population/README.md) and [CL758](../cl758_table_tool/README.md), both acquired on historic table commands reissued on simulated desk assemblies. Also supply nominal geometry and command bounds. Extra training in empty space used 1,024 random movement requests, each starting from rest. The offline teacher balances speed, pitch, final reference, effort and change of effort. No ball, camera examples, bounce labels, exact test tool, assisted pitch plan or true impact used in fitting. The direct controller uses three references, encoder deviations, previous issued and measured changes, requested pitch and speed, and optically estimated remaining time. Fit 9,886 one-step examples by regularized least squares on linear and 64 fixed random nonlinear features with overlapping time bins. A single read emits three increments. No backpropagation or optimizer at deployment.

On 128 independent movement requests using teacher-generated states, mean absolute increment error in counts was .80 vs 4.18 for holding across 1,205 reads. First actions scored .90 vs 3.95 and requests above .30 m/s in magnitude scored 1.00 vs 6.29. These trajectories keep a fixed request and start at rest. Live estimates change during motion. The test exposes the limits of teacher-forced accuracy.

In simulation keep the [CL775](../cl775_launch_energy/README.md) .70 starts, gate, original optical requests, CL761 gradual speed limit, non-pitch motor and command bounds. Each variant sees new images from its own path. Weights are fixed across drops. The inherited response estimates still update, but the learned pitch inverse does not use the parallel CL739 weight diagnostic. No evidence of new continual learning, active table retention or physical readiness. [CL780](../cl780_settling_transfer/README.md) varies post-movement settling under the same writes.

Use the CL775 environment. About 97.82 Python CPU seconds including training and scoring, excluding Node.

```sh
python -m scripts.continual.free_motion_fit
for k in 0 1 2 3
do
    python -m scripts.continual.free_motion "$k"
done
python -m scripts.continual.free_motion_score
python -m pytest -q tests/test_free_motion.py
```
