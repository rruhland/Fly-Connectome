# CL1704 · Learn from the normal Ready movement before the first drop

**The simpler preparation update retained every previous hit.** It added one hit over 72 original offers and nine in 192 mechanical trials on changed arms. Advance that version to [CL1705](../cl1705_ready_position_trial/README.md). The richer population model predicted ordinary table motion better but displaced a first lift on each panel. Reject it.

[Protocol](PROTOCOL.md) · [Implementation](../../scripts/continual/ready_from_table.py) · [Results](results.json.gz)

In simulation, reissue five small public CL651 table movements on each of 256 random bodies. For each axis, vary the gain, onset, frequency and damping of a step response. Use the known practice perturbation waveform with a random sign or zero. Fit the existing eight-tap observer solely from commands and rounded readings. Store the average estimated impulse coefficients and their covariance by joint.

During the first ordinary Ready preparation fit observed encoder displacements from the last eight relative target positions. Use one observation per read through the transient and a one-count observation noise scale. Condition each joint separately with the standard Gaussian formula. An unchanged axis stays at its prior. Carry only the resulting mean into the direct motor with its original covariance. Continue learning from each movement. No extra preparatory motion or scaled table reissue on the test body.

**Generic** retains the original table mean and the shape of its covariance for this conditioning step. It uses only the total coefficient variance per axis from practice to rescale that covariance. **Population** uses the full empirical mean and covariance. Pooled omits conditioning, reversed swaps the two proximal estimates after conditioning, and fixed and reset operate on the population estimate. Ready information enters once, before the first offer. Permission, images, expiry and opening commands used to prepare the arm are recorded. The motor sees its own subsequent encoders. Verify original prepared encoders, CL1680 issued commands and contacts on the unmodified arms.

| Original CL1680 / 1684 / 1693, 72 releases | First offers | Hits | High | Floor | Rapid measured / issued | First lifts lost |
|---|---:|---:|---:|---:|---:|---:|
| Prior | 15 | 88 | 80 | 79 | 24 / 33 | 0 |
| Population | 17 | 88 | 79 | 79 | 25 / 33 | 1 |
| Pooled | 15 | 86 | 79 | 79 | 22 / 32 | 1 |
| Reversed | 15 | 85 | 79 | 78 | 23 / 33 | 3 |
| Generic | 16 | 89 | 80 | 78 | 20 / 33 | 0 |
| Fixed | 17 | 89 | 82 | 82 | 30 / 32 | 1 |
| Reset | 17 | 90 | 82 | 80 | 28 / 33 | 1 |

| CL1693 repeated on eight changed responses | First offers | Hits | High | Floor | Rapid measured / issued | First lifts lost |
|---|---:|---:|---:|---:|---:|---:|
| Prior | 24 | 139 | 130 | 135 | 81 / 78 | 0 |
| Population | 30 | 149 | 138 | 137 | 80 / 83 | 1 |
| Pooled | 26 | 141 | 132 | 134 | 82 / 77 | 0 |
| Reversed | 28 | 147 | 137 | 137 | 81 / 80 | 0 |
| Generic | 29 | 148 | 135 | 138 | 80 / 85 | 0 |
| Fixed | 26 | 143 | 133 | 131 | 65 / 80 | 1 |
| Reset | 30 | 149 | 138 | 140 | 82 / 79 | 1 |

Primary consecutive powers require >50 mm/s upward speed and ≥45 mm rise at contact two and onward, before expiry. High uses 50 mm. Floor sums per-offer minima over −10, 0 and +10 ms free-flight shifts. Generic reached 66 first lifts vs 65 on original and 112 vs 105 changed. Pairs stayed at 22 and rose from 34 to 36 respectively. The single original gain was on CL1680. Omitting that setup erases it. Seven of nine changed-arm gains came from one camera group with the same launches across arms. The higher issued turns and reduced original floor deserve separate attention.

On unseen scaled CL641 movements, generic prior-to-play errors fell from .674 to .505 counts on original and .891 to .587 on changed arms. Population reached .495 and .571 respectively. These are means of the first 16 increments, averaged over probes in each block. This experiment has no new live camera result. The public R8 extracts lack the required preparation trace. CPU 6.12 seconds.

### Reproduce

Use a separate checkout with this study's outputs absent and Markdown retained. Keep the input studies intact. From the repository root with the existing Python, OpenCV, C++, EGL and Node environment, run

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.ready_from_table
.venv/bin/python -m pytest -q tests/test_spin_options.py
```
