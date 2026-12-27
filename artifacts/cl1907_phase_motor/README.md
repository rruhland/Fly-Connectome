# CL1907 · Earlier practice helped learn a second lift

On 16 later releases in familiar simulated setups, fitting a new joint-rate readout from earlier movement produced **13 consecutive pairs vs four**. Starting the fit at zero also got four. The new rate readout traded away six opening powers on CL1889. The gain on the 16 survived freezing most of the learning, with 12 pairs. Do not switch the player.

## What changed

[Train](../../scripts/continual/phase_motor_fit.py) · [Fit](fit.json.gz) · [Check](../../scripts/continual/phase_motor_score.py). Replace the pitch controller with a shared, 21-parameter continuous readout. Ten overlapping Gaussians in time around the initial optical forecast predict a rate, ten adjust for the per-joint body estimate updated with each encoder sample, one responds to measured lag. Outputs go through the original joint constraints. The phase advances one sample per issued decision. This deliberately removes later optical corrections to the pitch-rate proposal. Vision still determines start, stale limits, roll and stopping.

Practice on the first four of six drops per setup and impact law from [CL1902](../cl1902_repeat_damping/README.md). Same search budget from an imitation fit to those commands and from zero, using different random draws. Sample 48 candidates per iteration, retain nine to update mean and dispersion, 27 iterations, rescore finalists at five timing offsets. Optimize powered prefixes and height and speed margins, penalize abrupt movement and speed changes. No backpropagation. One run each, so the initialization effect needs replication. Control sees no reward labels or simulator state. Earlier bounce practice is already present, including in the Ready and reference policy stack. The zero initialization tests just this fit.

## Mechanical reissue

All offers included. Same camera histories and pan and roll as the archived players, with fresh pitch decisions, encoder learning and impact simulation. A powered contact after the initial bounce needs paddle speed above 50 mm/s, rise at least 45 mm and time before expiry. Count consecutive successes. Floor sums individual minima across 13 offsets through ±10 ms. Upper repeats at 50 mm. No triples. Additional 18 no-drop controls from other panels were checked for absence of activation. Same-history films reused across heights and re-aiming.

| Panel | Offers | Powers, reference → imitation → zero | Floor, reference → imitation | Upper, reference → imitation | Openings lost by imitation |
|---|---:|---:|---:|---:|---:|
| Practice | 32 | 40 → 57 → 39 | 38 → 53 | 38 → 49 | 0 |
| Later | 16 | 20 → 29 → 20 | 20 → 27 | 20 → 27 | 0 |
| CL1884 | 24 | 9 → 8 → 8 | 5 → 6 | 5 → 5 | 2 |
| CL1889 | 36 | 13 → 7 → 11 | 9 → 4 | 7 → 4 | 6 |
| CL1891 +40 mm | 24 | 12 → 12 → 12 | 11 → 11 | 11 → 10 | 2 |
| CL1891 +80 mm | 24 | 9 → 10 → 6 | 8 → 9 | 7 → 10 | 0 |
| CL1898 re-aim | 24 | 15 → 18 → 12 | 14 → 16 | 13 → 16 | 0 |

Later, imitation won 4 / 0 / 3 / 2 powers by setup. Freezing the observer at Ready got 28 powers. Fixing phase to a common 7.5 samples got 28. Removing the body estimate term got 26. Much of the gain came from the learned movement itself. No evidence here of memory carried across releases.

Five-joint measured rapid turns fell from 14 to 5 on later releases, issued from 14 to 2. Measured speed rose from 17.75 to 18.56°/s. Jerk per speed rose from 463 to 475 s⁻². Total measured reversals rose 110 → 121. Tail path over 500 ms after expiry averaged .24 → .09°. None of the gains in practice or later preserved every timing grade, rapid-turn count, speed within 5% and nonincreasing measured jerk per speed per offer. Try practicing the weak setups jointly and optimizing per-release motion costs.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/phase_motor.py) · [Tests](../../tests/test_phase_motor.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.phase_motor_fit
.venv/bin/python -m scripts.continual.phase_motor_score
.venv/bin/python -m pytest -q tests/test_phase_motor.py
```
