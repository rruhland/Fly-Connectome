# CL007 · Earlier single-joint corrections did not rescue more shots

[Protocol](PROTOCOL.md) · [Recorded inputs](cases.json) · [Replay arrays](records.npz) · [Results by panel](results.json) · [Code](../../scripts/continual/early_recovery.py)

The early camera cue appeared 3–8 ticks (50–133 ms) before the recorded stroke commitment on all 61 earned replies. We replayed 25 TT2260 development shots and 36 later replies from TT2280 and TT2290 across 22 distinct later launches. The unchanged commands reproduced all hit and legal outcomes with maximum contact departure velocity error below 1e−10 m/s. Of the 36 later replies, 14 were legal and 10 stayed legal with the same commands at both −1 and +1 mm ball height at the common cut.

Each timing allowed 20 three-tick corrections to a single joint. A paired save requires **the same correction** to return the original and both shifted balls. The first two numeric columns allow hindsight on each of 22 later losses. The remaining columns use one command per timing chosen entirely on TT2260 and applied to all later shots.

| When | Any save | Paired save | Fixed joint and change | Gained / displaced | Legal / 36 | Paired / 36 |
|---|---:|---:|---|---:|---:|---:|
| Early cue | 5 | 2 | 0 +0.14 | 1 / 0 | 15 | 9 |
| Commitment | 5 | 2 | 1 +0.14 | 1 / 3 | 12 | 8 |
| Six ticks later | 5 | 3 | 0 +0.14 | 1 / 1 | 14 | 9 |

Across timings only seven different losses had a nominal save. The early and commitment paired saves were identical (4921 leg 2 and 9964 leg 1). Waiting six ticks also recovered 8621 leg 1. Launch 9964 supplied 21 of the 26 paired winning interventions on losses. No timing reached the registered four-loss minimum. Every fixed change reduced paired wins. **Stop this pulse family.**

### Exploratory contact diagnosis

These bins use the unmodified shot's outgoing velocity toward the opponent. They are simulator diagnostics only.

| Original failure | Count | Saved at any timing | Paired save at any timing |
|---|---:|---:|---:|
| No racket contact | 8 | 2 | 1 |
| Contact with forward velocity ≤0 | 6 | 0 | 0 |
| Contact with forward velocity between 0 and 1 m/s | 4 | 1 | 0 |
| Contact with forward velocity ≥1 m/s | 4 | 4 | 2 |

[CL008](../cl008_early_warning/README.md) flagged four distinct losses and one win across camera and combined forecasts. None of those losses had even a nominal early save or a paired save at any time. See the [joined records](overlap.json). Predicting failure alone offers little guidance about which movement to use.

The 6,717 native simulations comprise 3,721 nominal plays including controls and clipped duplicates, plus two stress checks on each of 1,498 nominal wins. All unedited commands stay fixed. Camera feedback is not recomputed. Ten original 40-tick windows (six later) needed terminal zero padding. These are historical single-shot outcomes. They cannot establish the benefit of a closed-loop policy, count toward streaks or rule out earlier coordinated motion.

### Reproduction

From repository root, regenerate the report from the recorded arrays and verify the input hashes. The optional capture command requires an available logical CPU and the native simulation dependencies.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional full native replay
# .venv/bin/python -m scripts.continual.early_recovery capture 0
.venv/bin/python -m scripts.continual.early_recovery report
.venv/bin/python -m pytest -q tests/test_early_recovery.py
```
