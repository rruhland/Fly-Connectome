# CL1997 · Repeated weak bounces depend on the contact and the motion

**With perfect setup knowledge, the search found just one pair on the original 18 weaker drops.** It disappeared with a small change in timing. On the same offers with the simulated centered rebound raised from .55 to .63 at 2 m/s, a new search found eight pairs, three across every timing comparison. Replaying the original learner's unchanged movements produced zero pairs. There is room to learn new movements, particularly on the firmer response. A faster actuator alone gave much less benefit.

Use the 18 weaker offers from [CL1991](../cl1991_drop_shadow/README.md). One did not activate, so only 17 permit motion. Nine use a constant contact and nine combine speed dependence with racket recoil. Start with the same recorded camera decisions, body responses and expiration. The diagnostic teacher may look at the physical result for each proposed movement. Keep the active integer pitch changes within 8 nominal counts per read, 4 change of rate and 34 from Ready, without pan or roll. Each optimization uses 60 rounds of 36 proposed sequences with correlated changes across time and joints. Reissue finalists with dense physical scoring through expiry. The 45 mm consecutive powers require upward face motion over 50 mm/s beginning on the second collision. For timing, vary the initial vertical velocity to move first contact by approximately −10, −5, 0, +5 and +10 ms. These are changes in incoming speed as well as time.

| Condition | ≥1 / ≥2 / ≥3 | Same at 50 mm | Across all timing changes | ≥2 with original teacher | Mean face travel during hold, mm |
|---|---:|---:|---:|---:|---:|
| Unchanged learner | 9/0/0 | 5/0/0 | 7/0/0 | — | 4.9 |
| Original teacher search | 12/1/0 | 7/0/0 | 5/0/0 | 1 | 6.0 |
| One read earlier | 12/2/0 | 8/2/0 | 8/1/0 | 1 | 6.4 |
| Centered, level, no horizontal drift or spin | 11/5/1 | 6/1/0 | 6/1/0 | 2 | 6.6 |
| Drop 40 mm higher | 16/2/1 | 13/2/0 | 13/2/0 | 1 | 7.5 |
| Firmer rebound | 17/8/2 | 17/5/2 | 16/3/1 | 1 | 9.8 |
| Motor time scale ×1.25 | 14/2/0 | 9/2/0 | 6/1/0 | 0 | 6.5 |
| Firmer and faster | 17/9/4 | 16/6/2 | 13/4/2 | 1 | 8.7 |

The face continued moving for part of the 500 ms hold. With firmer rebound the teacher increased measured rapid turns from 2.94 to 4.00/s relative to the original learner. The normalized jerk fell from 465 to 429 s⁻² but speed rose too. Only the firmer and combined conditions yielded any pairs under the constant law, two of nine in each. Weak speed-dependent contact supplied five pairs when centered. Missing a movement in a finite search cannot establish impossibility or isolate a single mechanical cause. The [contrasts](CONTRAST.md) are changes in a model with no new camera observations. These hindsight paths are unsuitable for control, and there is no recommendation to change the physical setup.

[Search](../../scripts/continual/weak_room.py) · [Conditions](../../scripts/continual/weak_room_probe.py) · [Reissue and scoring](../../scripts/continual/weak_room_score.py)

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/weak_room.py) · [Tests](../../tests/test_weak_room.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.weak_room
taskset -c 0 .venv/bin/python -m scripts.continual.weak_room_probe
taskset -c 0 .venv/bin/python -m scripts.continual.weak_room_score
.venv/bin/python -m pytest -q tests/test_weak_room.py
```
