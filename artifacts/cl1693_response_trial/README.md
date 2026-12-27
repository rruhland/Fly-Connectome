# CL1693 · Does the new response correction travel to new setups?

**The existing online memory helped weak drops. The added correction earned zero extra hits.** With the original feedback, 22 of 24 releases earned a first powered lift and six got a second. Median one. Across the four new setups, keeping the response between attempts earned 28 total vs 25 reset each offer and 24 with a fixed prior. No third lifts. No activation on any of the four holds per player.

[Protocol](PROTOCOL.md) · [Roster](ACTIVE.md) · [Simulator](../../scripts/continual/response_trial.py) · [Live policy](../../scripts/continual/response_trial.cjs) · [Audit](../../scripts/continual/response_trial_score.py) · [Results](results.json)

Use each actor's own joint feedback, rendered public observations and memory, including on failed attempts. Retain earlier bounce practice and table-derived actuator knowledge. Setups change placement, camera age, spin, release height and motion. Each presents two attempts, two at a changed rebound and two at the original level, plus a hold. See the exact [schedule](ACTIVE.md). Fixed keeps response at the prior. Reset relearns within the movement only. Erase keeps the original CL1680 updates and sets just the new CL1692 contribution to zero. Reverse changes the sign of the new input. Size trains the extra correction from magnitude alone. All use direct joint commands and the same control limits.

## Independent checks and results

The Python scorer replayed the public estimator and independently reconstructed each active rate, update, command limit and hold. Each setup and role also reissued all 525 reads with the recorded observations, checked the camera clocks and audited actuator responses. It counts consecutive hits from the second physical contact, requiring speed above 50 mm/s, rise ≥45 mm and contact strictly before stop. High uses 50 mm. Rapid measured and issued turns use shared active intervals across all joints. Travel is maximum residual travel after stop in degrees.

| Actor | Hits | High | Reached 1 / 2 | Initial / changed / restored | Turns measured / issued | Travel |
|---|---:|---:|---:|---:|---:|---:|
| Signed | 28 | 26 | 22 / 6 | 9 / 8 / 11 | 7 / 26 | 2.15 |
| Erase | 28 | 25 | 22 / 6 | 9 / 8 / 11 | 7 / 17 | 1.98 |
| Size | 28 | 26 | 22 / 6 | 9 / 8 / 11 | 8 / 18 | 2.29 |
| Reverse | 28 | 26 | 22 / 6 | 9 / 8 / 11 | 12 / 24 | 2.27 |
| Fixed | 24 | 22 | 19 / 5 | 8 / 8 / 8 | 7 / 20 | 2.17 |
| Reset | 25 | 24 | 19 / 6 | 9 / 8 / 8 | 6 / 19 | 2.17 |

All four continually updating variants tied on **every release** at the primary threshold. Their first offers scored 2 / 0 / 1 / 2, as did reset. Fixed scored 2 / 0 / 0 / 2. Full measured turns in row order were 8, 7, 8, 12, 7, 6. Signed won three weak first lifts over reset (169314, 169315 and 169323 at about 51.37, 45.07 and 50.47 mm). It lost none. The +3 gain dropped to +1 at worst omitting one setup. The gain over fixed was four with no loss. All gains over reset came in the restoration phase. The drops differ across phases, so the phase totals alone cannot isolate retention. Erase had the same primary advantage and only a one-hit edge over reset at 50 mm.

**Reject the added correction.** Its six extra practice triples did not transfer, and rapid issued reversals increased. Keep the cross-attempt comparison for future tests. These are simulation development results on four setup histories. No physical, independent qualification, first-ever bounce or table retention claim. About 878.14 CPU seconds for acquisition and audits. An initial path error stopped before simulation.

### Reproduce

Use a separate checkout with this study's outputs absent and Markdown retained. Keep the input studies intact. From the repository root with the existing Python, OpenCV, C++, EGL and Node environment, run

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
for g in 0 1 2 3; do
  for m in signed erase size reverse fixed reset; do
    .venv/bin/python -m scripts.continual.response_trial "$g" "$m"
  done
  .venv/bin/python -m scripts.continual.response_trial_score "$g"
done
.venv/bin/python -m scripts.continual.response_trial_score
.venv/bin/python -m pytest -q tests/test_response_trial.py
```

The shared test reads CL1694 as well. Regenerating trace files will change timing fields and downstream hashes.
