# CL1966 · A second learned finish makes an early turn useful

On 113 separate CL914 follow-ups the arm improved **89 to 98** legal returns. It gained 12 and lost three. At native and both ±1 mm heights it improved **84 to 90** stable returns, gaining 11 and losing five. Preparing earlier without the wider finish lost ten net awards. This is a local comparison with an extra overhead RGB lens, assisted ball observations and historical incoming states. It clears the threshold to try playing full games. It gives no new median.

[Initial practice](practice.json.gz) · [Wider family](EXTEND.md) · [Teacher output](side_bank.npz) · [Additional practice](practice_front.json.gz) · [Transfer rule](TRANSFER.md) · [Transfer actions](transfer.json.gz)

## Mechanism

At recovery +8, use the [CL1962](../cl1962_rival_rgb/README.md) ridge prediction based on the ball and up to two previously available frames of the opponent's blade. Keep the most recent two image opportunities unavailable for delivery lag. Begin moving into a .55 rad pan offset from the public fixed home pose on the predicted side when the predicted lateral arrival exceeds .075 m in magnitude, height is below 1.10 m and duration is below .55 s. Keep responding to public score and optical observations. On the regular camera cue, use a [CL1940](../cl1940_posture_reserve/README.md) direct movement for short low arrivals. Extend it with a second local readout trained on 2,752 perturbed and mirrored CL909 optical forecasts for wider arrivals. Learn from simulated contact targets during practice. The acting motion queries nearby joint vectors and interpolates their terminal motion, without a search. Otherwise recover the difference in joint references one command at a time as the original player issues them. A later optical revision can affect only the commands that follow.

CL909 development met all eight narrow targets but displaced 32 other wins if this turn was used everywhere. On 32 other suitable postures neither withdrawal gave any wins. A direct learned finish from the new posture gave 24, 28 or 29 for .5, 1 and 1.5 reads of lead compensation. Choose 1.5 and restrict the early turn using the RGB prediction. On the full 159-shot practice set this moved 135 to 141 with 11 gained and five lost, stable 123 to 128. CL909 early predictions use whole-game exclusion. These cases shaped the gate and motor.

## Locked transfer

Reproduce every prior arm trace from recovery +4 to the cue and all 339 control outcomes at the three heights. Advance the new joint commands with standard motor envelope and clearance checks to the same cue. Match the incoming court at that point and grade without changing observations on the fly. No pre-cue speed or clearance failure. CL914 was used by other work including optical comparisons. It is separate from fitting this decision. No game choices are informed by these scores.

| Rule | Active | Legal | Net | All three heights | Net |
|---|---:|---:|---:|---:|---:|
| Ordinary | 0 | 89 | 0 | 84 | 0 |
| RGB, narrow and withdrawal only | 47 | 79 | −10 | 74 | −10 |
| Ball-only early estimate, both finishes | 35 | 91 | +2 | 84 | 0 |
| RGB and both finishes | 47 | 98 | +9 | 90 | +6 |

Nine low interventions all saved otherwise lost returns. The 21 wider finishes gained three and lost two. The 17 withdrawals lost one. The other 66 were unchanged. Without the early RGB evidence only two shorter low opportunities used that motor.

## Motion cost

On each of the 47 affected starts match the interval from recovery +4 to the shorter recorded native horizon or the end of the 46-command drive, whichever comes first. Compare the actual five joints. Measured speed increased 1.248 to 1.580 rad/s RMS. Absolute jerk rose 1,170 to 1,585 rad/s³, jerk per speed 937 to 1,003 s⁻², and rapid turns 4.53 to 8.32 per second. Issued jerk per speed rose 1,119 to 2,109 s⁻². The elbow also spent more time at the action bound. The arm spent less time there on the other four axes. Better local returns have a real movement cost. Check full trajectories and smooth the turn before considering deployment.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/rival_reach.py) · [Tests](../../tests/test_rival_reach.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_reach_native
taskset -c 0 .venv/bin/python -m scripts.continual.rival_reach_wide
taskset -c 0 .venv/bin/python -m scripts.continual.rival_reach_expand
taskset -c 0 .venv/bin/python -m scripts.continual.rival_reach_transfer
taskset -c 0 .venv/bin/python -m scripts.continual.rival_reach_score
.venv/bin/python -m pytest -q tests/test_rival_reach.py
```
