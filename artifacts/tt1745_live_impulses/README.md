# Do the two strongest individual changes survive fresh games?

**Neither earned a net save on the first matched shot.** Both improved the total on a single launch, 5822. Keep TT994 against TT1366. These 12 preassigned starts per role were a development test.

| Complete streaks | Prior | Earlier elbow tuck | Later wrist bend |
|---|---:|---:|---:|
| Total legal returns | 25 | 26 | 29 |
| Median | 2 | 2 | 2 |
| Immediate arm failures | 0 | 0 | 0 |
| Physical replies | 24/25 | 25/26 | 28/29 |
| Multiple changes at bounce returned | 4/11 | 5/11 | 8/15 |
| Consecutive multiple changes returned | 0/2 | 0/3 | 3/6 |
| Opposite crossings returned at receive line | 0/2 | 1/3 | 4/6 |
| Fast left returned | 1/2 | 1/2 | 1/3 |
| Fast right returned | 1/3 | 1/3 | 2/3 |
| Depth ≥1.10 m returned | 0/4 | 0/4 | 0/4 |
| Brush fallbacks | 0 | 0 | 1 |

The first eleven scores were 1, 2, 1, 2, 4, 1, 1, 3, 5, 1, 2 for each role. The last score was 2, 3 and 6 respectively. After returning the same right-side ball on 5822, the next incoming ball changed. The prior missed it. The two changed arms hit legal left-wing returns at −43.2 and −42.2 cm. Later returns and switches depend on both players. The four deep shots recur across roles. Three touched the paddle and none triggered the fast-wing rule.

[TT1744](../tt1744_first_impulse/README.md) supplied both changes after historical screening. Use the first public estimate on follow-ups only, with forward velocity below −4.25 m/s and projected lateral position outside ±20 cm at y = −1.53 m. Add −0.32 to elbow commands 0–3 or +0.32 to wrist bend commands 6–9 and clip to ±0.8. Each role carried separate online updates from the same TT994 memory. The changes themselves were fixed. All 12,183 signed commands passed native reissue. First interventions agreed on earlier controls and observations in all four pairs per comparison. The plans required two net matched saves, higher total, no lower median, no new immediate failure and at least 99% physical replies.

On launch 4415 the partner lost to a second bounce. The streak held at one across replacement serve 11332. The next legal return brought it to two and an arm failure ended it.

[Prior](prior/protocol.json) · [Tuck](tuck/protocol.json) · [Bend](bend/protocol.json) · [Results](../tt1746_impulse_audit/summary.json) · [Runner](../../scripts/experimental/tt1745_live_impulses.py) · [Audit](../../scripts/experimental/tt1746_impulse_audit.py) · [Tests](../../tests/test_tt1740_refresh.py)

Recheck the saved games in separate interpreters from the repository root.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
for role in prior tuck bend
do
    .venv/bin/python -m scripts.experimental.tt1745_live_impulses verify "$role"
done
.venv/bin/python -m scripts.experimental.tt1746_impulse_audit
```
