# CL322 · Conditioning joint coordination on starting angle

[Plan](PROTOCOL.md) · [Learner](../../scripts/continual/rate_basis.py) · [Verification](../../scripts/continual/rate_basis_score.py) · [Results](results.json)

Learn from 15 paired successes on CL310 panel A where the empirical adjustment made the shot legal and the same forecast alone failed. Both target directions contribute. Use the leading uncentered principal component of the change in joint rates. For the posture-conditioned version estimate the base joint component of the normalized direction from current pan by linear regression. Normalize the final vector to .020 radians per tick, scaled by the learned optical slowing. The learner has no additional award updates during evaluation. Both test groups are familiar development launches, separate from the 15 practice launches.

| Adjustment | Muted legal B / C | Muted legal / stable / target | Launches gaining / losing legal returns with conditioned basis |
|---|---|---|---|
| Pan-conditioned | 7 / 9 | 16 / 8 / 15 | — |
| Constant component | 6 / 8 | 14 / 6 / 14 | 2 / 0 |
| Shuffled pan | 6 / 7 | 13 / 6 / 12 | 3 / 0 |
| No pan | 6 / 8 | 14 / 7 / 13 | 2 / 0 |
| Direction of practiced velocity | 6 / 9 | 15 / 8 / 14 | 1 / 0 |
| Proportional increase | 9 / 9 | 18 / 11 / 16 | 0 / 2 |
| CL310 empirical | 8 / 9 | 17 / 9 / 15 | 0 / 1 |
| Forecast only | 4 / 5 | 9 / 3 / 9 | 5 / 0 |

All arms reproduced the same 30 legal, 27 stable and 27 targets on regular across the 25 paired launches. The conditioned version reached the requested half on 0/4 initial, 2/4 second, 3/12 next and 10/30 later muted attempts. It beat the constant direction by two, short of the three required. It displaced no legal wins versus constant. The proportional increase won all of the same shots plus two. Close the comparison. No claim for continual reward updates or qualification. Fresh Astra 6.3 high reviewer fresh_motor_review proposed the mechanism and strongest competing explanation. Primary implemented and verified. Model cost unavailable.

Under CL161 settings run `python -m scripts.continual.rate_basis_trials SLOT` for 0–3, then `python -m scripts.continual.rate_basis_score`. Worker CPU 132.58 s on 1,456 branches including small stability perturbations, excluding compiler subprocesses. The scorer reconstructed every command and checked nominal and perturbed outcomes against all three CL321 controls.

### Repeated builds

The [batch launcher](../../scripts/continual/native_batch.py) reuses identical C++ shared library builds only within one batch in an immutable checkout. No persistent or global cache. It needs Linux file locks and the same environment, compiler and dependencies in all workers. Use `python -m scripts.continual.native_batch rate_basis_repeat 0 1 2 3` for this study. The reissue path compares every field except timing in memory, preserving the recorded files. The launcher checks compiler flags and source, assumes unchanged headers and linked libraries during the run and does not alter simulator methods.

A first shared run took 32.60 seconds. In a separate sequential comparison the four original workers took 34.46 s elapsed and 135.85 total child CPU seconds including compilation. Sharing the five builds across four processes produced 15 cache hits, 33.57 s elapsed and 125.39 total CPU seconds. Every worker reproduced every recorded field except timings on all three runs. A single timing pair shows modest savings here. Reproduce the comparison with `python -m scripts.continual.native_batch_benchmark`. The runner does not collect Codex usage.
