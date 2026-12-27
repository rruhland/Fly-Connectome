# CL1812 · How much does it help to learn joint delay at the bounce frequency?

[Method locked before practice](PROTOCOL.md) · [Prospective simulated camera trial](PLAY.md) · [Trial chart](play.png) · [Public readout](../../scripts/continual/bounce_discovery.py) · [Checksums](files.sha256)

**Keep the existing player.** On 20 new simulated first drops, individual response earned 34 powered lifts against 28 ordinary and 33 frozen. Training with mean response earned 37. The new motor reached six, with the last hit just 5 mm from the edge. Rapid turns increased even on matched windows. All post-switch rapid turns on the individual motor occurred when the estimated flight shortened below eight reads.

## What changed

A high response over the first three reads can hide different delays. A command arriving after one read and a command arriving after three can have identical total displacement. Their phases differ by a quarter cycle on an eight-read flight. Estimate the response at the observed frequency, with a single learned rate law shared by shoulder, elbow and wrist. Keep the existing pan and roll policies. The question is whether this representation lets the arm restore travel *and* rise into the next impact more reliably.

At 30 Hz use the [CL1801](../cl1801_cycle_feedback/README.md) public switch condition. Require the first revised forecast, a ratio above .71 and at least half a read elapsed past its original forecast time. This can precede actual contact. Check the latest period estimate, 60 times the magnitude of forecast incoming vertical velocity divided by 9.81. Stay with the ordinary motor throughout if the estimate is below eight reads. At the switch, copy the eight impulse weights of each joint after learning from the current encoder. Automatic Ready provided the starting memory conditioned on table experience. Subsequent recursive least squares updates still determine the short response term.

Advance phase using the last period. Blend in one quarter of the shortest phase error to the latest revised forecast and one quarter of the interval discrepancy, bounding the observed period at 6–12 reads. Evaluate the complex sum of the eight impulse weights times exp(i·2π·k/period) for lags k from one through eight. Rotate by the current observed phase. This sign gives a candidate phase *advance* to counteract the estimated lag. The learned readout combines both components, unadjusted phase, period interactions, an exponentially decaying transition, current short response, command displacement and velocity, deviation from mean pitch, encoder discrepancy and encoder change. The coefficients are shared across all three joints. There is no future rollout, replayed stroke, release identity or physical outcome in a decision.

The [fit](fit.json) used 80 prior simulated bounce drops from CL1765, CL1774 and CL1771. Only 47 reached the new branch. The [offline search](../../scripts/continual/bounce_discovery_fit.py) started at zero and used 48 generations of 24 paired perturbations. Compare to the same search substituting the mean response per axis over those 47 drops. Train only on graded consecutive awards and movement costs. Motion uses measured rapid turns, issued rapid turns, issued jerk and visible postexpiry travel. Scoring uses nominal and ±10 ms release shifts. No backpropagation. Powers on the 47 reached 108 vs 83, or 106 with mean response. Rapid issued pitch turns rose from 22 to 83 or 76 respectively. The extra motion was already evident in practice.

## Mechanical screen

[Reissue code](../../scripts/continual/bounce_discovery_score.py) · [224 histories](results.json.gz)

Each player receives its own measured joint motion, rounded encoders and command history. The optical history, pan and roll commands and stop remain those of each archived film after divergence. Keep the CL1756 reset on the 160 older CL1755 offers. Check every ordinary updating, ordinary fixed and gated CL1801 reference against stored pitch commands, measured pitch and 13 shifted scores. Keep all misses. Four additional CL1770 unlaunched histories had no activation. Only the subsequent prospective trial tests fresh camera feedback under the altered trajectories.

A power needs paddle speed strictly above 50 mm/s, rise at least 45 mm and contact before expiry. Count consecutively starting at physical contact two. Rises omit the speed test. High uses 50 mm and the speed test. Floor sums each drop's minimum over 13 shifts in ±10 ms with the same issued commands. Depth counts reaching 1 / 2 / 3 / 4 / 8 powers. Rapid turns are direction changes at most three reads apart on one pitch axis, ignoring speeds ≤3°/s. The totals sum shoulder, elbow and wrist.

| Motor on 224 films | Powers | Rises | High | Floor | Depth | Rapid issued / measured |
|---|---:|---:|---:|---:|---|---:|
| Ordinary | 286 | 321 | 263 | 257 | 197 / 78 / 11 / 0 / 0 | 142 / 130 |
| Individual | 298 | 342 | 275 | 260 | 197 / 70 / 23 / 6 / 0 | 330 / 212 |
| Average, separately trained | 298 | 342 | 275 | 258 | 197 / 70 / 22 / 8 / 0 | 327 / 202 |
| Substitute average on individual | 294 | 342 | 271 | 255 | 197 / 67 / 23 / 3 / 0 | 322 / 204 |
| Impulse estimate from Ready | 298 | 343 | 275 | 258 | 197 / 69 / 22 / 8 / 0 | 322 / 220 |
| Hold first eligible clock | 296 | 341 | 273 | 250 | 197 / 71 / 20 / 7 / 0 | 80 / 107 |
| CL1801 gated phase | 297 | 343 | 274 | 255 | 197 / 72 / 21 / 6 / 0 | 195 / 173 |
| Ordinary frozen after Ready | 283 | 318 | 264 | 252 | 196 / 76 / 11 / 0 / 0 | 126 / 147 |
| Individual frozen after Ready | 292 | 338 | 273 | 251 | 196 / 68 / 21 / 6 / 0 | 302 / 224 |

The individual motor changed 94 trajectories. It gained 24 powers, displaced 12, kept all openings and lost eight pairs net. Omitting the largest gain leaves +10. Median stayed one. The first 86 offers earned 112 vs 105 ordinary, 113 average and 109 individual fixed. Later offers earned 186 vs 181, 185 and 183. These are reused setups with reset motor memory. All 116 weaker offers stayed ordinary with 127 powers. No evidence of improvement at weak rebound.

| Film source | Ordinary powers → individual | Average | Individual fixed | Ordinary → individual floor | Rapid issued | Rapid measured |
|---|---:|---:|---:|---:|---:|---:|
| CL1770, 40 first offers | 48 → 52 | 54 | 52 | 47 → 51 | 20 → 42 | 16 → 20 |
| CL1787, 24 intact quick offers | 40 → 45 | 44 | 42 | 39 → 42 | 26 → 49 | 27 → 36 |
| CL1755, 160 older offers | 198 → 201 | 200 | 198 | 171 → 167 | 96 → 239 | 87 → 156 |

Both motion gates failed, and mean response tied the individual motor. Across 218 eligible matched windows whole-arm speed rose from 24.0 to 24.8°/s issued and from 18.4 to 18.7°/s measured. Duration-weighted jerk per speed rose 547 → 595 and 488 → 513 s⁻². Reversals rose 2,518 → 3,107 and 2,271 → 2,660. Peak measured postexpiry path fell 3.89 → 2.84° over at most 15 intervals. Only 189 complete tails were available. The camera could still see motion after the last command.

### Where did the extra turns occur?

[Diagnostic code](../../scripts/continual/bounce_discovery_turns.py) · [Counts](turns.json)

After the screen I counted rapid turns at the read ending each reversal, using the revised period as a common time label for all archived players. Of 2,265 intervals from switch through first stopped read, 733 had revised period below eight. Carry the last period label onto the first stopped read. These shorter intervals account for 247 of 256 rapid commands and 113 of 140 rapid measured turns after switching. Respectively 133 and 65 occurred after a contact had already broken the power streak. Holding the initial clock gave one issued and eight measured rapid turns on those same shorter intervals. On intervals with period at least eight, ordinary → individual gave 63 → 9 issued and 51 → 27 measured. The controller cannot observe a broken power streak directly. No evaluator label was supplied as feedback.

## Responsive cameras

[Prospective roster](PLAY.md) · [Player](../../scripts/continual/bounce_discovery_play.cjs) · [Trial](../../scripts/continual/bounce_discovery_play.py) · [Reconstruction](../../scripts/continual/bounce_discovery_play_score.py) · [Results](play.json.gz)

Each role gets its own rendered side and gripper images, motion, dropped reads and actual stop in simulation. All 20 first offers have independent simulated arm draws. The selection of 16 higher rebounds out of 20 was deliberate to exercise the branch. These are new combinations in a familiar family with prior bouncing practice. This is no test of table-only transfer or memory carried across drops. The fixed comparison freezes arm learning after Ready while retaining live encoders and optical feedback. Average uses the separate matched fit with mean impulse response at flight frequency. Its ordinary short response still updates.

![Per-drop powered lift counts and one extended trial](play.png)

The four additional unlaunched controls test activation on the new motor alone. The check reconstructs preparation, command caps and timing and compares the repeated public clock, raw rate differences, issued pitch, measured motion, rounded encoders, impacts and grades. Matching observations through the first changed command checks that each divergence could arise from control. Each timing minimum replays separate initial flight shifts with the resulting commands fixed. No shifted images were rendered. No hardware, private records, launcher, permission, limit, sealed roster or standard player changes.

| Motor on 20 new starts | Powers | Rises | Floor | Depth | Rapid matched issued / measured | Rapid full issued / measured |
|---|---:|---:|---:|---|---:|---:|
| Ordinary | 28 | 33 | 24 | 15 / 10 / 3 / 0 / 0 | 10 / 13 | 10 / 13 |
| Individual | 34 | 40 | 29 | 15 / 10 / 4 / 2 / 0 | 19 / 14 | 34 / 20 |
| Individual frozen | 33 | 38 | 30 | 15 / 10 / 4 / 2 / 0 | 12 / 10 | 15 / 14 |
| Average | 37 | 43 | 28 | 15 / 10 / 5 / 3 / 0 | 21 / 22 | 38 / 34 |

Median stayed 1.5. All nominal powers also cleared 50 mm. At 50 mm the four floors were 24, 29, 29 and 28. No powered opening or repeat was displaced against ordinary. The individual rate law changed commands on 13/20, gaining one power on 181202, two on 181206 and three on 181209. All three had quick arms. Removing the largest gain leaves +3. Five attempts scored zero for every player. The individual player had four, three and four decisions before expiry on 181205, 181214 and 181220. On 181213 and 181216 its first eligible contact cleared the height requirement but moved at 36 and 40 mm/s. All four unlaunched holds stayed inactive. On the four .62 releases each player earned four powers. The new branch stayed off on all four updating runs.

The strongest nominal performance came from training with mean response. It gained nine powers without displacement, reaching six twice. It also issued more rapid turns. Individual updating gained two powers against its fixed counterpart and displaced one. Omitting the largest gain removes the net benefit. Neither the movement nor the learning requirement passed.

On 181206 individual earned five powers at all 13 shifts, while average reached six at 11 shifts and five at two. On 181209 all three new players reached six before the two-second horizon. The ordinary fourth attempt rose only 30 mm. Individual kept six at eight shifts and five otherwise. Frozen kept six on all 13. Average dropped to three once. The final contact of the individual motor was 71 mm from center on a 76 mm paddle, compared to 34 mm frozen and 36 mm average. There is little margin for another lift. These two illustrative cases were selected after scoring.

The matched window ends at the earliest stop of any of the four actors on that offer. Whole-arm speed was 24.5 → 25.5°/s issued and 20.3 → 20.9°/s measured for ordinary → individual. Jerk per speed was 563 → 615 and 500 → 532 s⁻². Reversals were 303 → 383 and 274 → 329. Over each player's own duration measured jerk per speed rose 498 → 538 s⁻². Peak measured postexpiry path was 2.76° for both, with 16 and 14 complete tails. The matched data's tail field starts at the shared cutoff and can include ongoing commands. Use the full data for postexpiry movement.

**The shorter clock problem reproduced.** On responsive individual trajectories all 30 rapid commands and 14 rapid measured pitch turns after switching occurred during the 142 intervals with period below eight. Twenty commands and four measured turns followed a failed physical contact. No such turns occurred during the 207 longer intervals after switching. The average motor also concentrated all its post-switch rapid turns in shorter intervals. The label uses the actual public period at that time, except that the stopped read inherits the last label. Different players saw different period histories.

## Decision

Keep the existing player. The new motor sustained some additional flights, but all gains in the main trial came on three lively quick setups. Unseen personal setup transfer, real movement and retention are unresolved. Next test whether a learned amount of phase correction can depend on the recent rate of change in the public forecast and on motion already committed by the arm. Compare to holding the initial forecast. Require both protected timing minima and fewer rapid turns during shortening arcs. Also require evidence of lateral control before extending the scoring horizon on the six-lift cases.

## Reproduction

Use the project's existing environment with NumPy, SciPy, OpenCV, MuJoCo, C++17, Node, Matplotlib and pytest. Run from repository root. To regenerate in a separate copy keep the prior artifacts and the two CL1812 protocol files. Start without generated CL1812 results since data writers use exclusive creation. Compare scientific fields since CPU readings and dependent hashes change. The activated setup used CPU 2 and the existing external OpenCV path.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 2 .venv/bin/python -m scripts.continual.bounce_discovery_fit
taskset -c 2 .venv/bin/python -m scripts.continual.bounce_discovery_score
taskset -c 2 .venv/bin/python -m scripts.continual.bounce_discovery_play 0 28
taskset -c 2 .venv/bin/python -m scripts.continual.bounce_discovery_play_score
taskset -c 2 .venv/bin/python -m scripts.continual.bounce_discovery_turns
taskset -c 2 .venv/bin/python -m scripts.continual.bounce_discovery_plot
taskset -c 2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_bounce_discovery.py
sha256sum --check artifacts/cl1812_bounce_discovery/files.sha256
```

Input hashes are included in the fit, screening, trial receipts, grading and diagnostic records. The [manifest](files.sha256) is for the files as delivered. Grading also accepts `--pending` to follow generation on the same core. A separate first-offer reconstruction for setup validation used 10.50 additional CPU seconds. Setup checks, inspection, plotting and tests are additional to the main experimental CPU totals.

Twelve [tests](../../tests/test_bounce_discovery.py) passed. Main CPU seconds were 173.58 fitting, 25.80 on the mechanical screen, 446.24 generating actor trajectories, 156.17 reconstructing them and 1.70 on the diagnostic. Total 803.49 s.
