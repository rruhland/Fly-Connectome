# CL2030 · Continuous simulated openings from historical measurements

**Keep this version for development only.** The [pilot](PROTOCOL.md) reproduced all 16,000 synthetic launches, each distinct and within the prescribed bounds. **199 draws (1.24%) needed a smaller rotation**, above the preregistered 1% limit. Those draws accounted for **119 of 122** launches close to a training measurement. Retain all of them. No games were played.

[Generator](../../scripts/continual/rally_mixture.py) · [Calibration](calibration.json) · [Example](example.json) · [Fixed audit](summary.json) · [Fallback analysis](fallback.json) · [Checksums](files.sha256)

## What changes

Each address (seed, game, point) returns a synthetic nine-coordinate initial state from the near end toward the far opponent. Point zero denotes the first opening. A new point number within that game gives an independent replacement draw without advancing any other game's stream. The generator does not choose an opponent, change the court, control either player or generate later replies. The narrow spin and lateral range of later reactive shots identified in [CL1967](../cl1967_rally_span/README.md) remain open. No claim of physical reachability, real player identity, unseen measured play or human-like sequences follows.

[Source](https://github.com/google-deepmind/competitive_robot_table_tennis/tree/54cf18e41a8f134d98ad38710001ed50aabb8ebc) © 2025 Google LLC, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). D'Ambrosio et al., [Achieving Human Level Competitive Robot Table Tennis](https://arxiv.org/abs/2408.03906), ICRA 2025. The historical [TT301](../tt301_rotated_releases/README.md) transform turns position, velocity and angular velocity 180° around vertical. It preserves table-relative height. [Extraction](../../scripts/continual/rally_mixture_sources.py) recovers these transformed measurements directly from published assessment decks, verifying each physical fingerprint. All 504 TT2400–2427 assessment states enter calibration. The 160 TT2428–2435 comparisons are disjoint by ID and physical state, held out only for this model. No unassigned data or outcomes enter the model.

The generator makes eight partitions of the standardized training data. For each group it chooses a peripheral anchor among up to 32 remaining candidates and adds its eleven nearest available neighbors. Draw a group uniformly. Rotate two random, orthonormal, zero-mean contrasts by 60–120°. The row transform Q satisfies QᵀQ = I and Q1 = 1. For a matrix X with twelve records, QX therefore preserves all nine sums and 45 distinct second products. A uniform output row preserves the original population mean and covariance in expectation. Negative weights are allowed. This is a synthetic mixture, including some extrapolation.

The whole group must stay inside TT301's six strict position and velocity limits with spin norm below 105% of the largest fit value (191.03 rad/s limit). After 32 unsuccessful planes the generator halves the last angle, up to 32 times. It never swaps groups or retries a shot based on its trajectory. Invalid inputs, corrupted calibration, degeneracy or unresolved bounds stop issuance. In the [post-pilot diagnosis](../../scripts/continual/rally_mixture_edges.py), smaller angles affected 24 distinct ordered groups and brought 49 launches within 1 cm, .05 m/s and 2 rad/s of a fit state. The other 15,801 draws had zero that close. A future test could distribute rotation unevenly within each group so a single near-boundary record need not restrict every row.

## Comparison with held measurements

| Population | Speed m/s | Spin rad/s | Absolute lateral speed m/s | Geometric far half |
|---|---:|---:|---:|---:|
| Fit, 504 | 4.04 / 5.31 / 6.32 | 21.7 / 51.1 / 80.4 | .13 / .73 / 1.55 | 490 / 504 |
| Held, 160 | 4.09 / 5.38 / 6.41 | 27.7 / 54.5 / 85.9 | .08 / .58 / 1.49 | 157 / 160 |
| Synthetic, 16,000 | 4.06 / 5.30 / 6.35 | 21.3 / 50.5 / 81.3 | .14 / .72 / 1.55 | 15,262 / 16,000 |

Values are 10th percentile, median and 90th percentile. Largest absolute synthetic correlation shift from fit was .021. Synthetic median spin was 4 rad/s below held. Free flight used the [TT25 fitted coefficients](../tt25/recorded-flight.json), standard gravity and spin decay at 480 Hz. Of all synthetic shots, 23 crossed table height before the net, 246 more failed net-plane clearance and 469 more fell outside the far rectangle. All count. The plane calculation omits collisions and edge interactions. It is a geometry diagnostic. The isolated sphere test reproduced the continuous-state solver's interpolated crossings on three examples within 1e-12.

| 100 blocks of 160 | Held coverage | Signed coverage | Joint distance | Close to a fit state | Beyond limits |
|---|---:|---:|---:|---:|---:|
| Resample recorded states | 90.32% | 80.15% | .1540 | 16,000 | 0 |
| Independent [TT26](../../scripts/experimental/tt26_receiving_speed.py) noise | 90.94% | 81.46% | .1529 | 7,089 | 235 |
| Synthetic rotation | 91.89% | 81.71% | .1549 | 122 | 0 |

Each block covers a held record if any sample is within .5 m/s speed, 12 rad/s spin and .35 m/s absolute lateral speed. Signed coverage replaces spin magnitude with signed x-axis spin and uses signed lateral velocity. Report mean coverage across blocks. Joint distance is the median across blocks of the mean absolute sorted distance over 128 random unit projections of all nine scaled coordinates. Close requires simultaneous Euclidean differences within 3 cm, .15 m/s and 5 rad/s. All these comparisons use the same 160 held measurements. They assess this model's distribution only.

## Reissue

From the repository root, using Python 3.12.14, NumPy 2.5.4, SciPy 1.18.1 and MuJoCo 3.17.0 for the isolated test, run the following.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 1 .venv/bin/python -m scripts.continual.rally_mixture 203001 0 0
taskset -c 1 .venv/bin/python -m scripts.continual.rally_mixture_audit verify
taskset -c 1 .venv/bin/python -m pytest -q tests/test_rally_mixture.py
sha256sum --check artifacts/cl2030_rally_mixture/files.sha256
```

For a rebuild in a separate copy retaining only the protocol under this artifact, run modules `scripts.continual.rally_mixture_sources`, `scripts.continual.rally_mixture_audit` and `scripts.continual.rally_mixture_edges` in that order. Redirect the first command that issues a shot to example.json. The [audit](../../scripts/continual/rally_mixture_audit.py) checked exact receipts, independent scalar reconstruction using the historical source values (maximum absolute discrepancy 5.69 × 10⁻¹⁴), and a second full run against the saved summary. Pilot and fallback diagnosis used 24.19 CPU seconds combined, excluding repeated verification and setup.

In Python use `bank = rally_mixture.load()`, then `receipt = bank.issue(seed, game, point)` and `shot = bank.verify(receipt)`. The indices are unsigned 32-bit integers. Hardware evaluation seeds 91000000–91099999 are excluded. Keep receipts and all launch metadata evaluator-side. The synthetic reset ID packs all three coordinates into a Python integer above 96 bits. Preserve integer precision when transporting JSON. The shot is outside the historical roster namespace and requires a separate evaluator with its own replay witness for any future games.
