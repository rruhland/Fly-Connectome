# CL1988 · Forecast continued joint motion while choosing the next pitch rates

**The motor adapts to a fast body. It does not solve the weak rebounds on the user's fitted response.** The update made the predicted readings much closer on all six simulated body groups. Its largest scoring gains came where the past quick specialist still played better. Do not substitute this movement for Desk or use it as hardware evidence.

At each of 30 reads a second learn a separate linear response per pitch from the reference that was actually applied and the encoder measurement that followed. Forecast continued movement over one and three reads at a retained target and the marginal movement from one increment. Feed these terms, including interactions with side image height and speed, to the same kind of direct rate readout as [CL1956](../cl1956_field_rates/README.md). The proposal has no contact signal, collision predictor, phase clock, identity, score or setup input. It gets no pre-drop probing. Use simulated nominal 7 ms issuance and rounded counts in this review, separate from CL1985 timestamped predictions. Pan and roll stay fixed. This is a simplified delayed camera stress.

Start from the CL1956 quick motor. Use measured large motions from another SO-101 as a response prior. Acquire rates on a distribution of simulated step responses generated from the [three external fits](../cl1985_echo_rate/README.md), with independent stretch, shift, attenuation, ringing and directional variation. Practice excludes the Desk step coefficients from those synthetic actuators. The geometries, disturbance and flight generator are familiar. Train a second rate law under a frozen monitor with equal exposure. For each fit, 112 generations of 24 perturbations plus incumbent on 16 two-offer settings lasting 34 reads each. Population search uses simulated consequences only during training. Test a different 160 pairs of 60 reads for each row. The reset, preceding-attempt-only and swapped-axis controls have exactly the same first attempt as carry. Swap exchanges the shoulder and elbow memories before the second attempt.

| Second drop powers | Carry | Reset | Frozen | Swapped | Cold | Table prior | Separately fit frozen | Desk | Quick | Broad |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| External variants | 174 | 170 | 169 | 171 | 175 | 171 | 170 | 69 | 133 | 126 |
| Desk | 72 | 74 | 76 | 76 | 77 | 73 | 75 | 106 | 23 | 89 |
| Desk firmer ball | 256 | 250 | 254 | 244 | 250 | 257 | 240 | 240 | 191 | 297 |
| Earlier arm, soft | 70 | 72 | 73 | 67 | 70 | 68 | 71 | 16 | 28 | 63 |
| Quick | 437 | 421 | 364 | 432 | 420 | 456 | 400 | 136 | 458 | 320 |
| Blended | 197 | 202 | 197 | 196 | 199 | 200 | 197 | 134 | 169 | 207 |

Count consecutive active returns after the first contact, with face velocity over 50 mm/s and ≥45 mm rise. At 50 mm threshold the quick carry motor still reached three on 101, and weak Desk reached two on one. Quick triples improved 54 to 101 vs frozen with 55 gained, eight displaced, or 93 to 101 vs reset with 15 gained and seven displaced. That cost measured rapid turns from 8.58 to 12.69/s and travel in the held half-second from 1.34 to 8.12 counts vs frozen. On quick the early forecast error fell from 1.15 to .51 counts. The table prior achieved 110 triples and 456 overall here despite larger prediction error, with 13.01 rapid turns/s. On weak Desk it reduced error from .89 to .63 counts but gained one opening and displaced five versus frozen. First drop totals for carry vs frozen were 451 vs 384 on quick and 68 vs 64 on Desk. Neither erased history nor learned responses establish that prediction accuracy alone yields more useful motion.

The [archive builder](../../scripts/continual/echo_motion_pack.py) reissues every body forecast and compares it to the full raw output exactly. Each compressed joints array contains both measured and issued 3-axis pitch counts ordered by policy, drop, offer, channel (measured then reference), read and joint. The results preserve every trial's simulated impacts, power, errors at opening, movement costs and the digest of the full records. The larger intermediate per-group JSONs and `comparison.json.gz` remain regenerable. Remove the generated files only in the separate reproduction checkout.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/echo_motion.py) · [Tests](../../tests/test_echo_motion.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.echo_motion_train
.venv/bin/python -m scripts.continual.echo_motion_score
.venv/bin/python -m scripts.continual.echo_motion_pack
.venv/bin/python -m pytest -q tests/test_echo_motion.py
```
