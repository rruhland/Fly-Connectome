# CL1945 · The delayed arm has more usable speed

**A different movement for each release, shared across three arms, raised delayed openings from 10 to 15 on 24 development drops.** With the speculative shoulder wave present, nine became 15. No second powered lifts. This is a mechanical diagnostic with hindsight. See the [search and reissue](../../scripts/continual/startup_capacity_score.py).

Search at the unchanged activation using the [CL1939](../cl1939_directional_response/README.md) signed arm and two plausible changes to its opening dip. Fixed optical observations and expiry, recomputed contact trajectories. Search 20 rounds of 28 proposals per group. Three groups specialize, one maximizes worst response. Each can learn from all four groups. Select one shared motor per drop and one per response using the round winners, prior movements and three timings. The selected movements were all new proposals. Verify them on 13 timings spanning ±10 ms including the selection offsets. Keep the single nonactivation in all denominators. Floor is the per-release minimum over all timings. First collision is passive.

| Response | Broad 45 mm / floor | Shared 45 mm / floor | Specific 45 mm / floor | Shared 50 mm / floor |
|---|---:|---:|---:|---:|
| Signed | 11 / 10 | 15 / 14 | 15 / 13 | 11 / 11 |
| Delay | 10 / 7 | 15 / 13 | 15 / 13 | 12 / 11 |
| Lead | 12 / 11 | 16 / 14 | 16 / 14 | 13 / 11 |
| Signed + wave | 11 / 10 | 15 / 13 | 15 / 12 | 14 / 12 |
| Delay + wave | 9 / 8 | 15 / 13 | 15 / 13 | 13 / 12 |
| Lead + wave | 11 / 11 | 16 / 14 | 16 / 14 | 14 / 13 |

On delayed soft arrivals the median first eligible blade speed without wave went from 79 to 244 mm/s across the 11 activations. Median rise went from 29.8 to 41.9 mm. Only three reached 45 mm, one across every shift. The shared movement retained prior timing-robust 45 mm openings. At 50 mm it lost one previous nominal signed success and a robust lead success without wave. Across delayed activations, mean measured speed was 19.1 vs 19.3°/s, mean normalized jerk 444 vs 403. With the wave the shared movements raised rapid turns from three to six. Independent ordering of the shoulder, elbow and wrist is useful, with a smoothness cost. Use these demonstrations for learning on other offers. No evidence of a need to identify the exact transient for each.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/startup_capacity.py) · [Tests](../../tests/test_startup_capacity.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.startup_capacity_score
.venv/bin/python -m pytest -q tests/test_startup_capacity.py
```
