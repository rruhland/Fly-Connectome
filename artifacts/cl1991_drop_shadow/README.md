# CL1991 · Learn during repeated drops with moving hands and two cameras

After one drop the learner kept **five openings the fixed broad motor missed and lost one**, for a gain of four over 24 later offers. Removing the best setup left two. All four later pairs and the single later triple were identical to frozen by score threshold. The joint success criterion failed. There were no powered initial collisions or runs of eight.

Use the [CL1982 arc observation](../cl1982_support_arc/README.md) and [CL1981](../cl1981_speed_curve/README.md) adaptation in the same public pipeline. Infer three rates directly from delayed camera marks, commanded references and measured feedback. Send the requests only to the simulated experiment. Retain the actual issued references, timing and estimated response across drops. The motor updates between drops and reacts continuously within them. No pre-drop movement. Earlier CL1968 learning starts with the same coefficients and its own memory. Each new setup begins at the broad prior. Fixed Desk is a separate specialist. A second player can use an existing episode only if every coefficient matches. Reissue its actions against the resulting public timeline and update its memory independently.

| Powered returns after initial collision | Curve | Previous | Broad frozen | Desk frozen |
|---|---:|---:|---:|---:|
| First drops, 12 | 10 | 10 | 10 | 9 |
| Second drops, 12 | 9 | 7 | 7 | 8 |
| Third drops, 12 | 13 | 10 | 11 | 9 |
| All 36 | 32 | 27 | 28 | 26 |
| Later 24 at 50 mm | 18 | 15 | 15 | 16 |
| Later 24 reaching one / two / three at 45 mm | 15/4/1 | 11/4/1 | 11/4/1 | 14/3/0 |
| Later 12 weaker | 7 | 3 | 3 | 7 |
| Later 12 firmer | 15 | 14 | 15 | 10 |
| Later eight with tilt | 3 | 3 | 4 | 4 |
| Later eight with spin | 7 | 4 | 4 | 6 |

All 36 offers registered the blade, 32 activated and none of those were marked late. At 45 mm require consecutive rises of at least that much from separation, local upward face velocity above 50 mm/s, beginning at collision two and before expiry. A pair therefore requires at least three physical contacts. Under weak contact only the Desk specialist had one later pair. Under tilt no arm paired. These are small crossed development histories. They share a simulated sensor distribution, reliable 30 Hz feedback, nominal 15 ms acknowledgment and the simulation's receipt rule. Physical misses, unseen holds, rejected releases and real notification delays can change the result.

On later drops mean rapid reversals per second were 4.40/5.48/5.75/2.73 in column order. Jerk per speed was 419/444/479/401 s⁻² and simulated residual travel at the face over the half-second hold averaged 7.94/9.93/11.37/3.71 mm. Per-offer median of the curve player's 95th-percentile proposal time including optical analysis was 6.7 ms, worst read 59.8 ms under shared CPU load. Rendering, upstream detection and communication are separate. This misses a 50 ms real deadline. The idealized simulation elapsed on its own clock.

[Trial loop](../../scripts/continual/drop_shadow_trial.py) · [Scorer](../../scripts/continual/drop_shadow_score.py) · [Example public transcript](scene-6.json.gz). The serialized reissue starts with the visual estimate, public marks and encoder observations. It checks all requests, acknowledgments and memory writes, then replays the measured arm responses and contacts from the issued references. The original run decoded both views on every offer. Regenerate pixels by rerunning the trial. The archive omits images and retains timestamps and readings.

**Offline only.** Known wrong activations with visible and hidden supports remain. A stationary mark can also generate a false learning signal under this version. The observer, proposals and state are for research comparisons. They grant no physical permission. No live launcher, motor settings or reserved trial changes.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/drop_shadow.py) · [Tests](../../tests/test_drop_shadow.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.drop_shadow_trial
taskset -c 0 .venv/bin/python -m scripts.continual.drop_shadow_score
.venv/bin/python -m pytest -q tests/test_drop_shadow.py
```
