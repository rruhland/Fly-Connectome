# CL2100 · Typical streaks improve on fresh simulated starts

**Median nine with ongoing memory vs 6.5 when frozen.** All 24 complete matches reached at least two legal returns. This is one stream with continuing memory. The generator draws first feeds within the original box with fewer very fast launches than a [measured reference](../cl2098_new_matches/README.md). These [new games](new-matches.json) were assigned after the [player and comparison lock](new-matches-lock.json). No measured qualification, verified 100 or hardware result.

| History | Median | >2 | ≥10 | ≥30 | Immediate | Best | Total | Opponent replies | Unsupported |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [CL2095](../cl2095_rally_continuation/README.md) updating | 9 | 22 | 11 | 2 | 0 | 50 | 296 | 295 | 0 |
| Same player frozen | 6.5 | 21 | 9 | 0 | 0 | 25 | 209 | 208 | 0 |
| [CL2077](../cl2077_rival_field/README.md) updating | 5 | 21 | 4 | 0 | 0 | 15 | 147 | 146 | 1 |

Online, in order

```text
11 4 5 12 9 17 50 6 10 6 2 21 9 13 33 4 11 6 4 5 23 28 2 5
```

* Twelve longer, seven shorter and five ties vs frozen. Total gain 87, first half +48, second +39. Omitting the largest improvement leaves +43 and median nine vs seven. Six new scores of at least ten and four lost. Two new scores above two, one lost. Writes ended at 311, 503 and 101 vs unchanged 0, 183 and 0. Compared to frozen, none of the *first* changed returns alone flipped an award. Later trajectories changed. The paired streams measure consequences of acting differently and receiving different balls. Attributing this gain to one specific memory or to immediate corrections is premature. The earlier [development panel](../cl2095_rally_continuation/README.md) did not show a comparable gain after excluding its best change.
* Twelve compact starts, median 9.5 and ten past two. Twelve lateral starts, median 6 and all past two. Across 271 consecutive pairs of actual rally replies, excluding initial deliveries, median change 27 cm laterally, 32 cm in depth and 1.37 m/s in longitudinal speed. Median interval between bounces on the near half 1.71 s. 176 lateral changes over 20 cm, 167 in depth over 25 cm and 174 speed changes over 1 m/s. This is variation against a reactive physical opponent with the historical public cue, stereo and overhead observations. The trial does not establish human-like coverage of every reachable arrival or transfer to real cameras.
* The acquired wide motor was used 84 times, earning 83 legal returns and 77 wins on the very next reply. Five further wide shots used earlier responses and two scored. Six of 26 high-front arrivals, six of 60 rejoin and five of 41 wait arrivals ended the match. Seventeen of 24 final faults had near-arm contact. Look at outgoing speed, direction and recovery alongside improved reach.
* The opponent returned 99.66% of legal arm shots, including five choices beyond the first requested reply. The missed reply led to a new service without any credit or loss of prior returns. Same count of opponent misses on the two other histories. Every match ended in an arm fault. Full reissue and native independent [online](carry.json), [frozen](frozen.json) and [reference](reference.json) proofs. No sampled overlaps in any history. The reference alone requested an uncovered cue on [start 24](reference-23.json.gz). Its raw comparison fails the support condition and is descriptive only.
* Measured normalized jerk 933 vs 944 frozen and issued 2,117 vs 2,134. On the shared development machine 662 of 32,649 online reads were late, 99th percentile 67.6 ms. This score uses simulated time and needs a separate real-time check. 2,497 CPU seconds in the play, replay and scoring counters. Setup and repeated resumptions add overhead. Prefix caches store independent per-game proofs under full history keys. A clean run can verify each history at once. The cut files contain offline diagnostic state and are excluded from the player.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rally_random100.py) · [Tests](../../tests/test_rally_random100.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rally_random100 seal
taskset -c 0 .venv/bin/python -m scripts.continual.rally_random100 play
taskset -c 0 .venv/bin/python -m scripts.continual.rally_random100_native carry
taskset -c 0 .venv/bin/python -m scripts.continual.rally_random100_native frozen
taskset -c 0 .venv/bin/python -m scripts.continual.rally_random100_native reference
taskset -c 0 .venv/bin/python -m scripts.continual.rally_random100_score
.venv/bin/python -m pytest -q tests/test_rally_random100.py
```
