# CL110 · Earlier preparation helped two starts on one grip

[Protocol](PROTOCOL.md) · [Reserved launches](../tt2405_cl110_roster/allocation.json) · [Direct player](../../scripts/continual/live_windup.py) · [Replay](../../scripts/continual/windup_trace.py) · [Audit](../../scripts/continual/live_windup_score.py) · [Results](results.json)

The immediate windup from [CL109](../cl109_windup/README.md) increased total returns by four in 16 fresh starts. **Stop the general change.** Gains concentrated on one grip, a successful deep response was displaced, and seven starts failed immediately in both arms. The inherited grip learner was active in both. No new predictor updated in this comparison.

| Complete games | Ordinary | Early |
|---|---:|---:|
| Returns by consecutive groups of four | 6, 0, 3, 4 | 5, 0, 9, 3 |
| Total | 13 | 17 |
| Median | 1 | 1 |
| Opening | 9/16 | 9/16 |
| Earned higher | 2/8 | 6/9 |
| Earned lower | 2/5 | 2/8 |
| Physical opponent replies | 13/13 | 17/17 |

The four twists in order were +.10, −.10, +.14 and −.14 rad on the 98 mm grip. In each group a prior-free CL087 estimate could carry through the starts. The windup begins on the first public camera cue after departure with at most .15 s estimated travel to y = −.45 m. The wrist uses the latest available correction. Both players generate a fresh TT2051 movement at the usual cue using their actual joint observations.

All nine paired first replies had the same camera estimate and onset time. On 6880 and 13572 the player saved shallow replies and went from one to four returns on each. On 10017 it lost a deep reply and dropped from two to one. On 2829 both won the first reply, then the games diverged and the total fell from three to two. The post-change distributions of incoming shots differ. The two saves are insufficient evidence that earlier movement helps all higher shots.

No premature trigger appeared. Across all 17 earned approaches the early player prepared for 8–11 controls, 169 commands. We reconstructed the grip updates, windups and 1,797 active commands and independently replayed every game. Both schedules had two unusable feeds replaced without score. Every streak ended with an arm fault. The early player saw 9 regular, 5 depth and 3 arc replies with no secondary target choice. Ten receive-line transitions had multiple large changes and five could not be classified. All 17 legal shots got a physical reply. The sample cannot certify 99% reliability or reach across the stand.

Native games used 54.08 and 68.23 CPU seconds plus 96.73 for replay, excluding setup. The new roster contains 16 starts and 16 continuation cards. Preserve allocated launches and archived games. The score runs from the repository root.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Regenerate only in empty case folders
# for slot in 0 1 2 3; do
#   for role in ordinary immediate; do
#     .venv/bin/python -m scripts.continual.live_windup "$slot" "$role"
#     .venv/bin/python -m scripts.continual.windup_trace "$slot" "$role"
#   done
# done
.venv/bin/python -m scripts.continual.live_windup_score
.venv/bin/python -m pytest -q tests/test_live_windup.py
```
