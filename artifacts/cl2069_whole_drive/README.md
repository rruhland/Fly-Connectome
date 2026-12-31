# CL2069 · Does learning to recover shoulder travel improve bouncing?

**No consistent advantage on the desk.** The arm trained from zero almost never reached its shoulder limit. Of 37 powered second contacts on the desk reconstructions, only ten encountered the ball a third time and three cleared it. The [CL2065](../cl2065_return_cycle/README.md) baseline reached 15 and cleared five with its shoulder at the limit in every case. The saturation was real, but removing it did not solve the problem.

[Practice results](screen.json) · [Paired test plan](PAIRED.md) · [Joint readout](../../scripts/continual/whole_drive69.py) · [Recurrent policy](../../scripts/continual/return_cycle65.py)

### Equal additional practice

Use 41 [CL2060](../cl2060_desk_lessons/README.md) acquisition demonstrations that worked under three response models. Regenerate the actual views and issued rates. Fit 56 candidate recurrent initializations with one-sided residuals at rate bounds and choose from those starts on a separate 144 simulated offers. Compare against zero weights and continued CL2065. Each has 72 coefficients, a learned four-read optical forecast and 360 additional rounds of 29 candidates including the parent, across 12 installations of three releases each. This is 375,840 physical simulations per starting policy. Score powered repetitions, explicit recovery of joint range, smoothness and proximity. All use the same practice worlds, advances and perturbation seed. The amount of earlier experience differs.

On 960 further offers with simplified sensing the demonstration start had 209 pairs and 61 triples vs 222 and 65 for the original CL2065. Stop this variant. The zero start reached 217 and 70, with 0.16% of active requests at the shoulder limit vs 77.53% for CL2065. Continued training reached 206 and 70, with 75.61% at the limit. Both met the permissive screen via triples alone.

### Chronological play with projected cameras

Counts are openings / pairs / triples. Consecutive powered strikes start at the second physical contact with upward blade speed over 50 mm/s and simultaneous 45 mm rise and separation before expiry. Include all waits.

| Additional training | New mixed 24 × 6 | Prior desk 8 × 8 |
|---|---:|---:|
| Zero start, online | 92 / 28 / 13 | 37 / 3 / 0 |
| Zero start, reset each offer | 89 / 29 / 8 | 36 / 2 / 0 |
| Zero start, updates disabled | 89 / 30 / 9 | 35 / 2 / 0 |
| Continued CL2065, online | 93 / 26 / 7 | 28 / 2 / 0 |
| Continued CL2065, updates disabled | 88 / 26 / 6 | 27 / 3 / 0 |
| Original CL2065, online | 91 / 28 / 6 | 37 / 5 / 0 |
| CL2039, online | 93 / 32 / 10 | 36 / 7 / 0 |

On new installations the zero start had five pairs on the first 24 offers vs seven for CL2039. Relative to freezing the new policy, updating gained one pair and lost three, gained four triples and lost none, and added nine powered strikes in total. The best was five. The additional desk pair over frozen came from one setup. Repeated practice on the previous learner did worse on desk despite extra exposure. Neither passed the paired requirement.

All 87,360 reads were reissued. With the zero start, mean subsequent travel on a held target was 11.41 counts vs 9.24 for CL2039 on desk. Measured speed-normalized jerk was 431 vs 371 there and 469 vs 408 on new installations. No promotion, MJPG evaluation or physical action. Investigate where the ball goes after a valid lift and what can be changed before the following impact.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/whole_drive69.py) · [Tests](../../tests/test_whole_drive69.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.whole_drive69_bank
taskset -c 0 .venv/bin/python -m scripts.continual.whole_drive69_train seeds demo
taskset -c 0 .venv/bin/python -m scripts.continual.whole_drive69_train zero
taskset -c 0 .venv/bin/python -m scripts.continual.whole_drive69_train previous
taskset -c 0 .venv/bin/python -m scripts.continual.whole_drive69_screen
taskset -c 0 .venv/bin/python -m scripts.continual.whole_drive69_live proxy-same
taskset -c 0 .venv/bin/python -m scripts.continual.whole_drive69_live shift
taskset -c 0 .venv/bin/python -m scripts.continual.whole_drive69_score
.venv/bin/python -m pytest -q tests/test_whole_drive69.py
```
