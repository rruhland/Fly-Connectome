# CL1751 · Earlier camera lessons saved two strokes and shortened three later games

**Keep the ordinary player.** Across 19 complete starts it earned 135 returns, as did the same learner denied extra teaching. Learning from earlier camera readings raised the median from four to five but earned 127 in total. Two direct saves and no direct losses. Later in the rallies it gave up ten net returns. On two shorter games exchanging only the starting statistics of the original optical learner reproduced both entire command sequences in opposite directions.

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/track_age.py) · [Forecast screen](screen.json) · [Active games](games.json.gz) · [Scores, choices and exchanges](results.json) · [Tests](../../tests/test_track_age.py) · [Hashes](files.sha256)

![Two direct saves and three shorter games in the matched prefix](rallies.svg)

## A new use for earlier observations

In [CL1744](../cl1744_forecast_competition/README.md) most teaching examples had long optical histories, yet the player could choose a new movement only on short histories. Here the arm learns once from each follow-up. For a long track, go back to its fourth consecutive inward reading. Compare the arrival estimated from that window using the player's rolling correction to the independent raw estimate four reads later. Wait for the ordinary later public optical label and correct for the shifted time origin. Use the raw initial forecast on the earlier window to avoid extrapolating the cue-plane calibration. That window supplies only a training example. No additional trial on the same shot.

For a short history, at most four inward packets at the public cue, do the comparison at the actual cue plus four reads. Use the ordinary calibrated initial forecast. Learn the signed advantage of switching forecasts from earlier labeled follow-ups, including faults. The ridge fit uses signed and absolute differences, intermediate votes and spread, track age and intercept from [CL1576](../cl1576_packet_duel/README.md). Select the raw forecast when predicted improvement exceeds the square root of ridge leverage. This is a heuristic. Retrieve the corresponding practiced CL908 direct rates, preserve four already issued and reconcile missed travel across four more. No rollout, teacher or backpropagation in this decision. The stored motor and cue retain task-specific assistance.

### Forecasts before action

[Screen code](../../scripts/continual/track_age_screen.py). All 24 historical CL930 original games, separate from CL1744. Predict before updating. Of 156 long follow-ups, 155 yielded a usable early lesson. All 19 short histories yielded comparisons before their own labels. Average absolute errors over x, height and arrival time use units of 30 mm, 30 mm and 10 ms. The credit column measures absolute error in the predicted difference of losses after clipping the label to ±2. Ordinary and raw use zero as a neutral prediction.

| Rule on ordinary trajectories | Replacements | First | First five | All | Credit |
|---|---:|---:|---:|---:|---:|
| Ordinary | 0 | .600 | .995 | .620 | .403 |
| Learn from early windows | 5 | .470 | .517 | .465 | .395 |
| Omit early windows | 0 | .600 | .995 | .620 | .401 |
| Clear extra learner per game | 0 | .600 | .995 | .620 | .445 |
| Rotate prior labels | 18 | .470 | .614 | .656 | .700 |
| Always take raw | 19 | .470 | .536 | .636 | .403 |

The estimate improved 24.9% and differed from omission on five launches. The summed gain of 2.928 fell to .668 without 9405. This passed the registered screen. These observations are from previously inspected development games. A more accurate later camera forecast need not yield a legal return.

## Full rallies with active feedback

[Native play](../../scripts/continual/track_age_native.py) · [Action and event audit](../../scripts/continual/track_age_score.py) · [Plot](../../scripts/continual/track_age_plot.py)

Every player starts with an empty optical gain and keeps learning it through and between games. All motions use the same native assembly and reactive TT2260 opponent, bounded rates at 60 Hz and public camera observations, receipts, references and encoders. Each actor learns only from its own chronological experience. A previously observed game is reusable after exact reissue of every command on its public inputs and verification of the launch. Any uncovered branch runs from launch with new images and fresh opponent responses. Serves score zero, opponent misses preserve the streak and arm failure ends it.

The launch cutoff at 215 CPU seconds was reached before index 19. All three actors completed the first 19 starts. The five remaining starts have no matched active result. The original earned 175 on its full 24, which is outside the comparison below.

| Player | First | First five | Total | Median | Best | Immediate failures | Final faults after contact |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 15 | 38 | 135 | 4 | 20 | 1 | 7 |
| Omit early teaching | 15 | 38 | 135 | 4 | 20 | 1 | 7 |
| Early teaching | 15 | 38 | 127 | 5 | 19 | 1 | 2 |

Omission matched every original command. Two longer games gained seven and three shorter games lost fifteen. Removing the best gain leaves −12. No opponent misses or fallback. On 9405 the 14th movement switched after 50 earlier examples and the run went from 13 to 16. On 5061 the third switched after 102 and the run went from two to six. Both approaches are also known local saves under [CL1565](../cl1565_optical_uncertainty/README.md).

### Why an earlier win can coexist with later losses

[Exchange plan](EXCHANGE.md). First command differences arose in eleven starts. In four the new learner requested the raw forecast. In seven the player kept the ordinary movement rule, with changed scalar optical gain after experiencing different games. All three shorter games began diverging through this second pathway. At the changed stroke both movements won on all three.

On 4305 the starting gains were .955179 original and .949350 after early teaching. Exchange only the sufficient statistics of this scalar at launch and keep updating. With the original gain the new learner reproduced every public write of the 16-return game. Giving the ordinary player the new gain reproduced the five-return game. The same exchange reproduced 11 and eight on 10511. On 9817 only the original player with the changed gain reproduced the other complete game. The reverse direction diverged at read 1101. These are diagnostic interventions on two already realized histories. They cannot establish a general advantage for either gain. Test how to preserve earlier optical calibration after a successful change in play.

[Additional check](AGE.md) · [Computation](../../scripts/continual/track_age_lesson.py) · [Choices](lesson.json). On the learner's own history compare teaching at the fourth reading and at the ordinary cue on the same 110 long tracks, with the same number of updates. Evaluate only the 16 short histories encountered. Fourth-reading teaching reproduced the five actual substitutions and .520 error. Teaching at the ordinary cue made none and scored .653, as did reset and omission. Rotating prior labels made 13 substitutions at .634 and also chose both immediate saves. Thus the two saves alone cannot establish that the correct pairing of lessons caused them. No changed rollout for this diagnostic.

### Motion and verification

Whole-game variation per second summed across five axes. Rapid turns are reversals within three reads of another on the same joint with both adjacent increments above .001. No rapid command turns. Speeds and visited trajectories differed.

| Player | Command variation | Measured velocity variation | Rapid measured turns | RMS speed rad/s | RMS jerk per speed s⁻² |
|---|---:|---:|---:|---:|---:|
| Original and omission | 5.60 | 33.57 | 3.67 | 1.131 | 953 |
| Early teaching | 5.56 | 33.17 | 3.63 | 1.107 | 967 |

Reissued 47,221 commands and reconstructed every active decision. [Separate native replay](../../scripts/continual/track_age_replay.py) matched all 3,127 public joint samples, placements, event digests and verdicts on both saves and the largest loss. [Witnesses](witness.json). Eight of eleven new games lack separate physical replay. No fresh-roster, timing, hardware or qualification inference.

## Reproduce

Run from the repository root. For regeneration use a disposable checkout without generated outputs in this folder. Reuse the CL1744 modules and committed source games. CPU cutoffs can change the final prefix on another machine. The plot headline and tests describe the archived outcomes. CPU seconds including startup were 1.52 screening, 218.12 playing, 10.36 scoring, 45.29 physical replay, 1.32 chart and preview, 3.73 checking teaching time and 5.39 testing. Total 285.72 before rounding, excluding short inspections and hashes. The first lesson audit stopped when an identical action tape had different optical gain history. The completed audit re-estimates that scalar in exposure order and checks the actual decisions and errors.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1751_track_age/files.sha256
taskset -c 4 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_track_age.py
# Regeneration
taskset -c 4 .venv/bin/python -m scripts.continual.track_age_screen
(ulimit -t 255 && taskset -c 4 .venv/bin/python -m scripts.continual.track_age_native)
taskset -c 4 .venv/bin/python -m scripts.continual.track_age_score
(ulimit -t 68 && taskset -c 4 .venv/bin/python -m scripts.continual.track_age_replay)
taskset -c 4 .venv/bin/python -m scripts.continual.track_age_lesson
taskset -c 4 .venv/bin/python -m scripts.continual.track_age_plot
```
