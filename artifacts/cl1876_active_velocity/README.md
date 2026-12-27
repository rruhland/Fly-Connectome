# CL1876 · Did the correction reach the arm in time?

**At the first change to the body with extra delay, 17 of 24 movements had different commands by 100 ms. None had different physical positions in the simulation.** Even under stable loading, motion learned during a first use improved average position tracking but worsened velocity tracking on all 24 first uses. Keep the current players.

[Post hoc protocol](PROTOCOL.md) · [Results](results.json) · [Reader](../../scripts/continual/active_velocity.py) · [Tests](../../tests/test_active_velocity.py) · [Checksums](files.sha256)

## What changed before the deadline?

Reuse [CL1867](../cl1867_body_surprise/README.md)'s simulated three-joint movements. Compare full learning with the readout frozen at activation after eight supplied preparation writes. Count trajectories that differ at least once by each deadline on **any** axis. Each cell gives commands / continuous positions / integer encoder readings. Time begins at the first active write.

| Stable load | 100 ms | 167 ms | 300 ms | 400 ms |
|---|---:|---:|---:|---:|
| First use, 24 | 16 / 11 / 8 | 19 / 17 / 15 | 24 / 23 / 23 | 24 / 24 / 24 |
| First switch, 24 | 17 / 0 / 0 | 19 / 12 / 5 | 24 / 22 / 18 | 24 / 24 / 23 |
| First restoration, 24 | 17 / 12 / 8 | 17 / 16 / 16 | 23 / 22 / 21 | 23 / 23 / 21 |
| All, 144 | 91 / 38 / 25 | 100 / 79 / 63 | 130 / 117 / 106 | 131 / 131 / 129 |

All first uses share the same opening memory and first write. The frozen actor issues the raw sequence on these movements. Later comparisons include effects of previous learning because each actor receives its own measurements. Nine of 144 first writes already differ. The [results](results.json) distinguish ever differing by a deadline from differing at that read alone. For instance 25 encoder paths had differed by read three and 23 differed at that read. A very small physical difference qualifies here. No estimate of useful paddle speed follows from these counts.

## Separating velocity from position

[CL1867's scorer](../../scripts/continual/body_surprise_results.py) compares unrounded movement against a rounded encoder goal. Its active velocity errors reproduce for every role. A shared scale is possible because the saved delayed panel includes the raw **continuous** path under the same requests, preparation, lag and body, with loading removed. Rounding this path reproduces every target exactly. Subtract corresponding signed increments, take the absolute value and convert to °/s at 30 Hz. These are averages over intervals. The grader alone sees the unloaded reference.

| Stable load, 144 movements | First 3 | First 5 | Reads 6–16 | All 16 | Both rounded, 16 | Original mixed, 16 | Active position error, counts |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | 3.368 | 2.345 | .091 | .795 | 1.374 | 1.361 | 3.798 |
| Full | 3.246 | 2.380 | .598 | 1.155 | 1.505 | 1.538 | 2.541 |
| Frozen | 3.244 | 2.327 | .350 | .967 | 1.427 | 1.442 | 3.060 |
| Reset | 3.338 | 2.406 | .552 | 1.132 | 1.491 | 1.514 | 2.989 |

Full reduced continuous active velocity error on six movements and increased it on 138 against raw. The mean excess remained at least .351°/s after omitting any of the 24 histories. All three axes worsened on average. Against frozen, eight improved and 125 worsened. On first use, active velocity error rose .784 → 1.102°/s vs frozen while active position error fell 3.711 → 2.861 counts. Reversing the load raised velocity error .795 → 1.148°/s vs raw with two gains and 142 losses. This reuses the same histories.

The imposed equilibrium shift quickly becomes nearly a constant offset. Raw can then track velocity closely while missing position. Removing an existing offset requires some relative motion. The original position benefit stands. The practical question is **when** to make that adjustment. On restoration full beat raw for velocity over the first five intervals (2.214 vs 2.303) yet lost to frozen (2.114). Whole-movement velocity alone cannot decide whether the change helps a strike. There was no ball, camera or real arm in this audit.

## A next experiment with actual play

Test whether ordinary motion teaches the arm to change its rate early enough for the next observed return. [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) places two near-face frames at 111 and 117 ms after activation and later lows at 303 and 389 ms. Frame arrival differs from exposure and impact. Use these as diagnostics only.

* Borrow the separation of fast and persistent adaptation from [Smith, Ghazizadeh and Shadmehr (2006)](https://doi.org/10.1371/journal.pbio.0040179). Keep the lagged command response across movements. Start a separate short-lived signed **velocity** residual at zero, updating it from each newly received encoder increment after subtracting the predicted response to executed commands. Fit its decay and uncertainty on separate training histories. Compare with carrying the residual between movements. Check prediction before updating on held commands, reversals and actual irregular clocks.
* Give a bounded direct joint-rate readout the estimated residual still expected at the public optical forecast and the learned effect of a current write by then. Suppress the added rate when the write cannot arrive in time. Train its weights by score-only perturbations on separate movements, subject to the same limits and stops. Preserve phase and visibility vetoes. Test a smooth fixed rate adjustment with the same authority. Count changed commands, measured motion and time remaining to contact separately.
* Use [responsive camera play](../../scripts/continual/arc_choice_play.py) with different ordinary preparations and independent changes in delay, initial movement, load sign, ball and camera. Fork identical memory after preparation on each offer for frozen, updating and wrong-association comparisons. Keep chronological carry and reset runs separate. Score gains and displaced second and third powered strikes per offer, contact speed and location, timing minima, first use and restoration. Require no worse first-strike coverage, matched-speed jerk, rapid turns or 500 ms post-stop travel. Check table play again with the acquired state. Disclose prior bounce practice.

## Reproduce

From the repository root in the [CL1725 environment](../cl1725_preparation_effect/README.md), run the following. The reader verifies saved output by default. To regenerate, use `--record` in a separate copy without results.json. The writer refuses replacement.

```sh
sha256sum --quiet -c artifacts/cl1876_active_velocity/files.sha256
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -B -m scripts.continual.active_velocity
.venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_active_velocity.py
```

Ten tests passed. Recording, verification and tests took 5.45 CPU seconds, excluding initial exploration and development. No new simulation, player change or physical operation.
