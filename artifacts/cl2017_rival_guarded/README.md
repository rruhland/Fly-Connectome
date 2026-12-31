# Joint clearance in complete rallies

**All previously observed contacts with the table disappear on these two development rosters.** The CL2010 lift on the CL2000 player did not reliably improve the rally score. Retain the check through recovery and compare a smoother mechanism. The same simulated ball tracker and extra overhead camera as the earlier rivals remain necessary. No new independent starts, hardware throughput or real safety result.

| Complete starts | Earlier 24 | Next 24 |
|---|---:|---:|
| Median, settle → pressure → guarded | 7 → 8 → 7.5 | 5 → 6.5 → 6.5 |
| Returns, same order | 181 → 194 → 187 | 139 → 197 → 203 |
| Above two / immediate / best, guarded | 20 / 0 / 21 | 20 / 1 / 26 |
| Opponent replies / returns | 186 / 187 | 203 / 203 |
| Fallback count | 1 | 3 |
| Multiple changes between arrivals | 149 | 160 |
| Wide awards / attempts | 44 / 50 | 41 / 52 |
| Pressure credit before first overlap → guarded | 186 → 187 | 179 → 203 |
| Minimum checked separation, mm | 6.75 | 9.03 |
| Measured rapid turns per second, pressure → guarded | 5.03 → 4.90 | 4.51 → 4.79 |
| Issued rapid turns per second | .081 → .108 | .028 → .107 |

An opponent miss preserves the count. A replacement serve adds zero. Only a missed arm return ends the game. All first differences vs pressure occurred after a cue. No gain or loss on that immediate matched shot. On distinct subsequent balls four games were longer and nine shorter in the earlier set, five longer and three shorter in the next. After removing the largest gain in each set, net changes were −20 and −12. The carry player learned from 202 and 216 available outcomes. A matched frozen control is required before attributing any difference to learning.

The 480 Hz collision monitor is independent of the scoring engine and ran through every serve, recovery and failure. A clean sampled sweep cannot certify clearance between samples or on hardware. Measured RMS speed was within 1.4% of pressure on both. Jerk per speed increased about 1%. On next, rapid turns increased 6.2% at similar speed, missing a descriptive 5% screen. Issued rapid changes also increased on both sets. Lateral landing range −.340 to .428 m and −.294 to .375 m. This does not certify full human variation. Per-decision p99 was 59.3 and 58.0 ms. 397 and 439 policy calls exceeded the nominal 60 Hz budget.

Every saved action was regenerated and every game independently replayed in the stock simulator with image and geometry checks. Each replay may reuse its own validated game snapshot under `~/.cache/fly-connectome/court-proofs`, keyed by archive and source hashes. Use a clean HOME for a fresh computation. Scored CPU cost about 1,434 s, excluding setup, repeated work on restart and discarded fragments. No launcher changes.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rival_guarded.py) · [Tests](../../tests/test_rival_guarded.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_guarded next
taskset -c 0 .venv/bin/python -m scripts.continual.rival_guarded earlier
taskset -c 0 .venv/bin/python -m scripts.continual.rival_guarded_witness next
taskset -c 0 .venv/bin/python -m scripts.continual.rival_guarded_witness earlier
taskset -c 0 .venv/bin/python -m scripts.continual.rival_guarded_score next
taskset -c 0 .venv/bin/python -m scripts.continual.rival_guarded_score earlier
taskset -c 0 .venv/bin/python -m scripts.continual.rival_guarded_score summary
.venv/bin/python -m pytest -q tests/test_rival_guarded.py
```
