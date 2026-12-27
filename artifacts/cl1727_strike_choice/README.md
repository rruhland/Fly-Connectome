# CL1727 · Online strike selection spent every trial on a shared failure

**Keep the original player.** The learner tried a different ending nine times and received nine failures. On those exact approaches the ordinary ending also failed every time. Learning a single success rate from the nine outcomes discouraged trying the alternative on easier shots, including two complete misses it could have returned legally at all three tested heights. Freezing award estimates earned two additional returns over the learner. The same result held with frozen preparation.

[Protocol](PROTOCOL.md) · [Choice](../../scripts/continual/strike_choice.py) · [Replay](../../scripts/continual/strike_choice_score.py) · [Results](results.json.gz) · [Tests](../../tests/test_strike_choice.py) · [Hashes](files.sha256)

![Outcomes by increasing ordinary projected gap](choice.svg)

## What the player could know

Use [CL1696](../cl1696_early_refit/README.md)'s native evaluations of all 228 follow-ups from [CL1609](../cl1609_split_pace/README.md), CL914 then CL1102. At the first inward packet the primary preparation predicts a sustained five-joint movement from previous approaches. It updates from later public cues after generating each movement. At the ordinary cue, the original forecast and proposed joint target give an estimated gap along the paddle face. On 71 gaps above 55 mm, choose whether to keep the ordinary ending or use the first-ranked CL1696 refit. Both share exactly the same commands and measured joints before this decision. The refit is an expensive offline solver. No active controller changed.

Learn a decreasing curve of ordinary success versus gap from 159 earlier CL909 outcomes in [CL921](../cl921_stroke_risk/README.md). Pool adjacent violations and apply one success and one failure per fitted block. Compare the interpolated success estimate with the alternative's success rate, which starts with one success and one failure. Choose the alternative if its estimate is higher. Update only the chosen ending with its nominal award. The alternatives' paired outcomes, contact, perturbed heights, launch identity and future receipts are excluded from the decision. The launch reset control clears award updates before each new game.

## Native outcomes under continual preparation

Each panel has 24 historical launches. Stable requires the same command sequence legal at nominal and both ±1 mm starting heights. The last two columns compare with the ordinary ending under the same preparation. The original waiting player had 200 contacts, 180 legal and 166 stable. None of its 28 complete misses was hit by either ordinary preparation.

| Award learner | Refits | Contact | Legal CL914 / CL1102 | Legal | Stable | Legal gained / lost | Stable gained / lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary ending | 0 | 200 | 92 / 90 | 182 | 168 | 0 / 0 | 0 / 0 |
| All warnings | 71 | 212 | 89 / 92 | 181 | 168 | 9 / 10 | 7 / 7 |
| Both estimates updating | 9 | 201 | 92 / 90 | 182 | 168 | 0 / 0 | 0 / 0 |
| Both frozen | 27 | 207 | 92 / 92 | 184 | 169 | 3 / 1 | 1 / 0 |
| Reset each launch | 27 | 207 | 92 / 92 | 184 | 169 | 3 / 1 | 1 / 0 |
| Cold updating | 18 | 205 | 91 / 92 | 183 | 169 | 2 / 1 | 1 / 0 |
| Rotate earlier ordinary awards | 0 | 200 | 92 / 90 | 182 | 168 | 0 / 0 | 0 / 0 |
| CL921 risk ≥ .5 | 24 | 207 | 92 / 92 | 184 | 169 | 3 / 1 | 1 / 0 |
| Freeze only ordinary | 7 | 200 | 92 / 90 | 182 | 168 | 0 / 0 | 0 / 0 |
| Freeze only refit | 36 | 208 | 92 / 89 | 181 | 168 | 4 / 5 | 2 / 2 |

- Updating changed 18 of the frozen decisions. It gained one and lost three nominal returns against frozen. The deficit remained one to three after any single launch omission, including recomputing award history while keeping preparations fixed. On the first follow-up per launch ordinary, frozen and updating all scored 40 legal and 37 stable out of 48.
- Frozen rescued 11580 leg 5 at all three heights, and skipped the other stable miss rescue, 4708 leg 5. Both rescues were on CL1102. Frozen also displaced a nominal win at 10309 leg 4 on CL914.
- With first-packet preparation frozen at its CL909 memory, the ordinary ending and updating both scored 183 legal and 168 stable. Frozen awards gave 185 and 169, again gaining three and losing one nominal win. Refitting every warning gave 180 and 166. These controls share the same approaches.

## Why a better prediction can make a poor choice

[Secondary plan](DIAGNOSIS.md) · [Calculation](../../scripts/continual/strike_choice_diagnosis.py) · [Counts and rankings](diagnosis.json) · [Plot](../../scripts/continual/strike_choice_plot.py)

The first five alternatives had gaps of 130–182 mm. All five failed with either action. Before the first potential rescue at 10451 leg 2, the alternative's estimated chance was down to .143 against .531 for ordinary. Before the stable rescue at 11580 it was .111 against .250. Across all warnings the alternative succeeded on 18 of 28 ordinary wins and nine of 43 ordinary failures. Its observed zero of nine came from a far more difficult subset.

Compare one success and one failure at a time, counting ties as half. Lower fitted cost correctly ranked alternative success 80.5% of the time across all 71 warnings. On the 19 where the choice mattered, lower cost ranked a gain over a displaced win only 43.3% of the time, 30.0% on CL914 and 48.6% on CL1102. Lower fitted radius gave 37.8% pooled. A larger ordinary gap gave 67.8%. There are only two gains and five losses on CL914, seven gains and five losses on CL1102. These small paired comparisons describe the archive.

Even selecting the best gap threshold with both outcomes known, CL914 could reach 93 legal and, under a separately optimized threshold, **no more than the ordinary 86 stable**. Its nominal threshold of 91.02 mm yielded 92 legal and 83 stable on CL1102, gaining two and one without losses. With hindsight on CL1102 its own optimal thresholds scored 94 legal and 85 stable. Arbitrary hindsight choice could score 94 / 97 legal and 87 / 88 stable across the two panels. The predeclared promotion requirement failed.

A useful next test would collect balanced, paired training examples of direct endings over moderate gaps in simulation. Learn the change in award relative to the ordinary movement. Include ties in the data, count displaced wins and reserve disjoint launches for transfer. A rescue estimate based entirely on the most difficult attempts transfers poorly to these moderate gaps.

## Movement and limits

Mean over the same available nominal interval within each of the 71 warnings, summed over five joints for variation and rapid turns. A rapid turn is a second reversal within three reads with adjacent increments each above .001 in magnitude. Commands are normalized rates and measured speed is in rad/s. The archive retains per-axis means for turns and variation. No rapid command turns occurred.

| Ending choice | Command variation | Command RMS | Measured velocity variation | Measured rapid turns | Measured RMS | Measured jerk / speed, s⁻² |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 3.16 | .212 | 19.55 | .37 | 1.10 | 421 |
| Updating | 3.12 | .214 | 19.25 | .37 | 1.11 | 408 |
| Frozen | 3.20 | .223 | 19.87 | .54 | 1.15 | 413 |
| All warnings | 3.43 | .241 | 21.87 | .94 | 1.25 | 436 |

The frozen advantage came with more rapid measured turns. Speeds differ. These are isolated native grades on inspected development histories with later observations and opportunities held fixed, even when a changed action would have ended play. No new native runs, free play, real exposure, hardware, safety, fresh transfer or streak result.

## Reproduce

One numerical thread. Primary replay took 3.98 CPU seconds, secondary analysis .56, plot verification .05 and final tests 1.27. The scripts create their outputs exclusively. Reproduce in a clean output directory with both plans retained. Tests and checksums can run against the existing archive. Timings in generated JSON vary.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.strike_choice_score
.venv/bin/python -m scripts.continual.strike_choice_diagnosis
.venv/bin/python -m scripts.continual.strike_choice_plot
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_strike_choice.py
sha256sum -c artifacts/cl1727_strike_choice/files.sha256
```
