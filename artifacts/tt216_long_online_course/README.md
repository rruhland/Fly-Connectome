# Does an initially better learner keep improving across 216 full games?

The starting learner earned 187 returns on the 24-game frozen transfer test, versus 110 for the ordinary motor learner. That checkpoint starts a new chronological stream of 216 complete games on the original stock body. The 72 measured releases recur in three independently shuffled visits. Every opening and every subsequent opponent aim is continuously drawn across the original four-dimensional bounds. The far paddle reacts to the actual incoming physical ball each time. [Starting evidence](../tt207_reuse_retention/README.md) · [All 216 assigned streams and the separate held exam](protocol.json)

The learner carries its rolling motor bank and recent movement-reuse outcomes across every game. The first 16 launches also have a frozen control from the common starting state. Frozen copies after 72 and 216 games play the same 24 held release IDs as the original transfer test. Opening failures, opponent faults and zero-return points count in every scheduled comparison. During a point, two actors that choose different successful strokes can later receive different physical balls despite identical opponent draws.

The simulator supplies stereo observations, own encoders, actual issued commands, and sparse outcomes to the learning rule. The controller already has an articulated-body physics model and earlier rewarded joint movements to generate and test candidate actions. Motor changes and local reuse outcomes are learned without backpropagation. A virtual predicted landing does not earn a real motor-memory update.

The measured opening flights come from the CC BY 4.0 Google DeepMind competitive robot table tennis dataset. The pinned download below reproduces the input bytes used here. Only the opening flight comes from this recording. Every later ball in the point is physically played by the opponent. [Dataset and license](https://github.com/google-deepmind/competitive_robot_table_tennis/tree/54cf18e41a8f134d98ad38710001ed50aabb8ebc)

The same command can continue interrupted training from its last completed point. The motor archive and the reuse outcomes in the chronological tape reconstruct the complete learned state. Visit-boundary checkpoints include the separately loadable outcome table and verify motor continuity and the release roster.

```sh
curl -fsSL https://raw.githubusercontent.com/google-deepmind/competitive_robot_table_tennis/54cf18e41a8f134d98ad38710001ed50aabb8ebc/rallies.json -o /tmp/tt25-rallies.json
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt216_long_online_course seal
python -m scripts.experimental.tt216_long_online_course live
python -m scripts.experimental.tt216_long_online_course frozen
python -m scripts.experimental.tt216_long_online_course exam72
python -m scripts.experimental.tt216_long_online_course exam216
python -m scripts.experimental.tt216_long_online_course report
```

## First visit to all 72 releases

The active arm scored **394 legal returns**, with 459 by the opponent. The median point reached four arm returns, 18 scored zero, 31 reached five, eight reached fifteen and the longest reached 26. The motor bank stayed continuous. The arm recorded 139 additional confirmed reuses of a movement, 134 followed by a real return and five by a miss. The endpoint consequently carries 200 such examples from its current and earlier practice. [Motor checkpoint](live-72.npz) · [Complete action/event history](live-72.json.gz) · [Learned reuse outcomes](reuse-72.json) · [First-visit results](visit-72.json)

On the first 16 assigned streams, active versus frozen practice gave 89 versus 87 arm returns, and 103 versus 101 opponent returns. The median was four versus two, with seven versus four games reaching five. Each reached 15 twice. Four active games improved, two shortened and ten tied. The paired mean difference was 0.125 arm returns per game, with a bootstrap interval from −5.25 to +5.06. This comparison allows adaptation across and within games.

Using lateral position and height at the same deep receiving plane, the arm returned **271/276 ordinary wings, 104/123 ordinary centers, 19/44 low wings and 0/16 low centers**. The separate legacy coverage field classifies width upstream and height downstream. It calls one laterally traveling low return central upstream. The consistent-plane counts are in the first entry of `visits`, under `coverage`. The complete held exam and two returns to the same release roster with newly drawn trajectories measure how much skill persists.

After those 72 additional games, the frozen arm scored **164 arm / 188 opponent** returns on the same 24 held streams where it had started at **187 / 211**. Median fell from 5.5 to five, the longest point from 35 to 24 and the number reaching fifteen remained three. Seven games grew, eleven shortened and six tied. The paired mean change was −0.96 returns, with a bootstrap interval from −4.63 to +2.42. This held comparison gives no evidence that the initial advantage grew with more practice. [Checkpoint-matched held results](held-age-72.json) · [Full exam](exam72.json.gz)

## Second visit to the 72 releases

The second independently shuffled visit gave 421 arm and 486 opponent returns, versus 394 and 459 on visit one. The longest game rose from 26 to 40 while the median moved from four to 3.5. Seven release IDs that previously scored zero now reached at least five and four previously reaching five scored zero. Four previously below five reached fifteen and five previously reaching fifteen fell below five. The individual courses used fresh random opponent trajectories on each visit. The second visit still returned none of 13 low central deliveries at the common deep receiving plane. [Two full visits, per-release changes and coverage](visit-144.json) · [Verified motor checkpoint](live-144.npz) · [Outcome memory](reuse-144.json) · [All 144 native points](live-144.json.gz)

## Completed training and pause boundary

All 216 assigned full games finished before the user paused the project. The arm made **1,165 legal returns** and the opponent made **1,360**. Across all launches the median was three, 56 games ended with zero arm returns, 87 reached five, 20 reached fifteen, and the longest reached 40. The successive visits scored 394, 421 and 350, with medians 4, 3.5 and 2. Four releases that had scored zero on visit two reached five on visit three, while two went from at least five to zero. Each visit drew new trajectories. [216-game analysis](visit-216.json) · [All actions, outcomes and learning history](live-216.json.gz) · [Final motor memory](live-216.npz) · [Final reuse outcomes](reuse-216.json)

At the common deep receiving plane the arm returned 798/817 ordinary wings, 319/372 ordinary centers, 48/122 low wings and 0/49 low centers. Total loop CPU was 3,016 seconds for 2,187 simulated seconds, or 23.0 ms/control. The final frozen exam was paused at 13 completed games of 24. The saved exam tape and array archive match by SHA-256. The earlier 24-game entrance and game-72 assessments are complete. [Partial final exam](exam216.json.gz) · [Resume checkpoint](exam216.npz)

## Retained ability after all 216 games

The resumed final frozen exam finished all 24 original held streams. At course entry, game 72, and game 216, the arm scored **187 → 164 → 239** legal returns. The opponent scored **211 → 188 → 263**. Median arm rally length moved from **5.5 → 5 → 8.5** and the number reaching 15 went from **3 → 3 → 6**. Fourteen final games lengthened relative to entrance, seven shortened and three tied. The paired mean change was +2.17 returns per game, with a release-bootstrap interval from −2.25 to +6.17.

All 28 identical delivered balls shared by the entrance and exit exams kept their outcome, including two misses. All three final held low centers were missed. The final motor bank produced longer play on several streams inside the original bounded opponent law. It has yet to demonstrate consistent broad-table returns. [Complete assessment](results.json) · [Held comparison and shot coverage](held-age-216.json) · [All 24 final games](exam216.json.gz)
