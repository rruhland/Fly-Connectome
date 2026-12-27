# CL1829 · Which next returns got easier?

[Plan](PROTOCOL.md) · [Archived cuts](cuts.npz) · [Native outcomes](trials.json.gz) · [Paired scores](grid.json) · [Complete games](games.json.gz) · [Game scores](results.json) · [Checksums](files.sha256)

**One of two apparent next-shot gains survived the optical comparisons.** The raw player in [CL1819](../cl1819_rally_advance/README.md) had reacted to a new camera speed estimate one or two reads after the cue. In seven games both it and the fixed early player earned that shot and received another. The raw player then returned seven of seven, the reference five. On a closer check the improvement across small changes in height came entirely from one game.

![Matched returns and counterfactuals at nine heights](next.svg)

## Separate the incoming ball, camera error and arm recovery

Replayed each recorded launch up to the first actionable inward camera reading for the **next** return. The nine pairs include seven first differences at a velocity revision, plus two from earlier changes to the original optical gain. All nine had the same requested opponent target within each pair. None of the 18 next returns used a new speed-triggered or ordinary four-read revision. One, fixed on start 16, used early preparation. Thus direct use of the accumulated optical gain on that next movement cannot explain these two gains.

Check the actual movement and the same CL908 direct motor waiting for the ordinary camera cue. For the remaining comparisons use the waiting motor. Treat the difference of initial forecast minus the later visible estimate of arrival at y = −1.53 m as an estimate of camera error in all six coordinates. Remove it, or add the paired error to this trajectory's later estimate. As a control, issue the other player's waiting commands at the local cue. The latter matches movement relative to the cue, allowing different times from first inward sight. A later camera estimate is neither exact ball position nor information available at the decision. These interventions are diagnostic only.

Hold each movement fixed while shifting incoming ball height by −1 to +1 mm in .25 mm increments at the first inward packet. Repeat on the other recovered physical state, retaining the original ball's position, orientation, velocity, spin, integration warm start for its free joint and simulation time. The other non-ball state includes more than the arm. Initial joint differences had norm at most 6.39 microradians. Across 810 paired checks the physical state exchange changed zero verdicts. This test has little leverage on larger posture errors.

| On seven revision pairs | Fixed nominal | Raw nominal | Fixed across heights | Raw across heights | Fixed / raw through all nine |
|---|---:|---:|---:|---:|---:|
| Actual | 5 | 7 | 59 | 62 | 5 / 6 |
| Both wait | 5 | 7 | 59 | 62 | 5 / 6 |
| Remove estimated error | 6 | 7 | 60 | 63 | 6 / 7 |
| Exchange estimated error | 6 | 7 | 59 | 62 | 6 / 6 |
| Exchange whole movement | 3 | 3 | 27 | 32 | 3 / 3 |

- **Start 13** had a 96 mm shift in where the next incoming ball bounced. Estimated height at the cue was 43 mm below the later estimate for fixed, 11 mm below for raw. Both touched on all nine shifts. Both earned eight. With estimated error removed both earned nine. With errors exchanged fixed earned nine, raw eight. A single nominal win overstates the evidence here.
- **Start 15** had a 361 mm shift in the next bounce. The later visible height estimate fell from 1.326 to 1.123 m. Estimated approach speed increased from 2.37 to 2.82 m/s along the table. Fixed earned six and raw nine, unchanged after removing estimated errors. Exchanging errors gave five and nine. Neither waiting movement won at the other cue. These two ball paths required different actions.
- **Other five pairs** won every height on both sides in all four main comparisons. The two separate scalar-gain pairs also won every height on the actual movements. Swapping errors there lost all nine fixed returns on start 11.

The seven-pair advantage across heights vanished when omitting start 15. **Reject a general placement advantage.** Changing the previous stroke also changed the reactive opponent's motion, ball speed, spin and incoming observation. These data do not isolate lateral placement as the cause. All nine height checks on one incoming shot are correlated.

## Smoother change during a rally

Keep the CL1819 raw trigger, direct joint memory, calibrated camera cue, early preparation and recovery. On an eligible packet, blend the new velocity into the old one over three reads using squared sine weights at the interval midpoints. Repay the cumulative difference in travel, including earlier writes, with a symmetric six-read pulse subject to the same limits. Each additional correction begins from the movement selected so far. Keep all issued writes. The ordinary scalar gain still learns from the actor's own later optical observations across starts. This is an acquired movement comparison. No extra memory or claimed improvement to retained learning. No planning teacher, hidden state or gradients in deployed decisions.

**Smoother commands kept the median of seven and increased the total from 170 to 180.** They passed all planned gates except the comparison of rapid measured turns with fixed early preparation. Keep the existing player.

| Player | Blocks of six | Total | Median | Best | Issued variation/s | Measured rapid turns/s | RMS speed, rad/s | RMS jerk, rad/s³ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 24, 47, 26, 33 | 130 | 5 | 15 | 5.383 | 3.4641 | 1.045 | 1,057.25 |
| Fixed early | 24, 65, 23, 32 | 144 | 5 | 18 | 5.488 | 3.4645 | 1.067 | 1,072.03 |
| Raw | 34, 55, 35, 46 | 170 | 7 | 17 | 5.556 | 3.5331 | 1.087 | 1,077.40 |
| Gradual | 29, 72, 39, 40 | 180 | 7 | 20 | 5.538 | 3.4938 | 1.087 | 1,071.82 |

The direct player returned all 24 openings, touched 166 of 180 follow-ups and earned 156 later returns. All four actors received a legal opponent reply to every legal return and had no fallback or opening loss. The gradual actor encountered 131 multi-change follow-ups. The same five axes and 60 Hz clock were used throughout. A rapid turn repeats a reversal within three reads with both adjacent magnitudes above .001. No rapid issued turns.

- Against fixed early, seven longer games and one shorter. Net +36, +28 without the largest gain. One direct rescue and no immediate losses. Relative to ordinary, +50, +35 without the largest gain.
- Against raw, four longer games and four shorter. Net +10, +1 without the largest gain. All 12 first changed strokes had equal awards, and on all ten with another offer **both returned it**. The entire increase came later. First differences through velocity revisions contributed +4 and through the retained scalar calibration +6. Neither subset retained a positive gain after dropping its best game. No evidence the more gradual movement systematically induced easier next shots.
- On the gradual actor's own 16 revisions, compare the raw and gradual proposals against the same prior commands. Across the transition, the median largest adjacent joint command change fell .159 → .124, maximum .555 → .350. One clipped gradual revision retained .487 command units of cumulative travel discrepancy, versus none for raw. Another revision could arrive before a proposed transition completed. On the 12 realized changed strokes, measured RMS jerk fell 834 → 826 rad/s³ from the first different command to the earlier contact. Whole-game jerk per speed fell 991 → 986 s⁻². The small gain over fixed early on absolute jerk came at slightly higher measured speed and more rapid turns. Test carryover beyond the first two affected shots and measured recovery in new games before considering a change.

## Scope and verification

Earlier CL1790 development games in order. Native stock court with TT2260 and assisted camera tracking. Every serve adds zero, opponent misses preserve score and only an arm fault ends the streak. No sealed or fresh trials, qualification, hardware or changes to any existing player. CL908 used earlier offline demonstrations. On the isolated next returns both command evaluators agreed on every nominal and perturbed branch. All nominal contacts and awards matched the archive. The 755 compared five-axis pre-contact readings agreed within 2.45 × 10⁻¹⁵ rad. The first cut run compared a live event structure directly to serialized JSON and stopped. The successful capture compared canonical event digests. An initial native trial stopped on an 8.9 × 10⁻¹⁶ rad difference. The completed check used a 10⁻¹⁰ tolerance through the last pre-impact sample.

Reissued all 21,443 commands of the gradual player from its own public history and checked every launch. Reuse required every command to match. Twelve complete trajectories required new native play. No second physical replay of those new games. The native intervention checks above concern the earlier recorded players only.

Nine tests passed. Recorded CPU seconds including import and shutdown were 173.66 for cut recovery, 92.36 for interventions, 1.53 for grid analysis, .10 for the figure, 365.00 for full games, 15.38 for scoring and 3.66 for tests. The two initial stopped checks used 23.58 and 25.40. Total 700.68 s using unrounded times, excluding short inspections and checksums. Usage accounting unavailable.

[Cut recovery](../../scripts/continual/reply_effect_pairs.py) · [Native comparison](../../scripts/continual/reply_effect_native.py) · [Chart](../../scripts/continual/reply_effect_chart.py) · [Smooth transition](../../scripts/continual/reply_effect_smooth.py) · [Full play](../../scripts/continual/reply_effect_games.py) · [Analysis](../../scripts/continual/reply_effect_score.py) · [Tests](../../tests/test_reply_effect_pairs.py)

Reproduce from the repository root with the pinned CL1819 and prior inputs. For regeneration retain the plan in a separate copy without generated CL1829 files. Timings affect hashes and the 365 CPU second launch and 400 second in-game limits for full play.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 4 .venv/bin/python -m scripts.continual.reply_effect_pairs
taskset -c 4 .venv/bin/python -m scripts.continual.reply_effect_native
taskset -c 4 .venv/bin/python -m scripts.continual.reply_effect_score grid
taskset -c 4 .venv/bin/python -m scripts.continual.reply_effect_chart
taskset -c 4 .venv/bin/python -m scripts.continual.reply_effect_games
taskset -c 4 .venv/bin/python -m scripts.continual.reply_effect_score games
```

Verify the archived version with the same environment.

```sh
sha256sum -c artifacts/cl1829_reply_effect/files.sha256
taskset -c 4 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_reply_effect_pairs.py
```
