# CL1930 · Resume ordinary play after a practiced correction

**Three practiced saves led to another 12 ordinary returns.** On the 24 reused starts, the primary median rose from 5 to 7.5. The stricter comparison reached 8 with one rally of 43. The gain beyond the practiced saves was sensitive to tiny differences in the ordinary learner and the opponent's subsequent replies. On older histories the rule lost two previous wins. Keep this as a development result. No qualification or transfer claim.

| Player | Returns | Median | Maximum | Longer / shorter | Net after removing best change |
|---|---:|---:|---:|---:|---:|
| CL1790 fixed timing | 144 | 5 | 18 | — | — |
| Movement and flight | 173 | 7.5 | 23 | 6 / 4 | +15 |
| Half tolerances | 232 | 8 | 43 | 9 / 3 | +48 |

[Primary plan](PROTOCOL.md) · [Secondary comparison](CONTRAST.md) · [More compute](EXTENSION.md) · [Audit](results.json) · [Checksums](files.sha256)

![Complete scores on the same 24 starts, highlighting three practiced interventions and one additional match](streaks.svg)

## How the controller works

Keep the [CL1790](../cl1790_fresh_effort/README.md) fixed timing actor, assisted tracker and ordinary optical updates. At four reads after its public recovery trigger, [compare](../../scripts/continual/sequence_guard.py) the last twelve encoder and reference samples with each of three taught recoveries. Require RMS angle disagreement at most .05 rad, increment disagreement .012 rad per read and normalized outgoing flight error at most one. Match both the nearest sequence and the earlier single-read retrieval. The comparison halves those three tolerances. Both players update their own optical histories in chronological order.

An accepted match starts the [CL1912](../cl1912_forked_intercept/README.md) common preparation before the opponent's reply is visible. Choose a practiced movement from the first incoming direction. Apply [CL1920](../cl1920_reach_tolerance/README.md) continuous feedback with its 50 mm rule. The ordinary actor keeps receiving the actual observations and outcomes. Give it control at its next recovery trigger. Only the public tracker, joint angles, references and public awards enter these decisions. Prior practice used teacher-assisted movements. The three taught starts recur verbatim in this development panel.

## What happened after the direct save

| Zero-based start | Ordinary score | Primary score | Takeover → ordinary control, reads | Returns after handoff |
|---|---:|---:|---|---:|
| 2 | 7 | 10 | 750 → 834 | 2 |
| 4 | 3 | 9 | 322 → 396 | 5 |
| 7 | 15 | 15 | 738 → 822 | 7 |
| 8 | 3 | 9 | 306 → 382 | 5 |

Three direct saves on the taught starts, then 12 more legal returns under ordinary control. Each of the three matched its practiced outgoing and incoming flight exactly at the first comparison. The other acceptance used the start 8 movement on start 7 after a −123 mm lateral revision. This preserved the matched return and ended with the same score as ordinary play. The stricter rule abstained on start 7. No direct save on a new recovery.

[Initial screen](screen.json) · [Primary](games.json.gz) · [Earlier responses and short secondary prefix](transfer.json.gz) · [Complete secondary](conservative.json.gz)

## How much was carried from earlier games?

Starts first changed by a takeover gained 15 returns in each comparison. On ten other primary starts and eleven stricter starts the first change came four reads after an ordinary cue, through a different accumulated optical gain. These starts gained 14 and 73 returns respectively. At that first divergence, neither comparison directly saved a matched incoming ball. The primary lost one such shot on start 16. Most changes in scores came on later shots.

On the 43-return start, the stricter player never activated the guard. The first difference came at read 265 on start 13. The optical gain changed from 1.068163 to 1.071608. Peak change over the first four five-axis commands was .000175 in normalized rate. Both returned the matched shot. The next incoming bounce moved 135 mm horizontally. Start 21 similarly rose from 9 to 28 after the first difference at read 812. The next bounce moved 27 mm. This sensitivity makes a score gain weak evidence for more accurate control. A [separate court replay](witness.json) verified the unusual 43-return game from the same starting assignment. It reproduced all 4,582 issued steps and 88 contacts, matching joint observations, events and placements through arm fault. The replay was selected after seeing the long score.

| Whole-game motion | CL1790 | Primary | Half tolerances |
|---|---:|---:|---:|
| Measured RMS speed, rad/s | 1.067 | 1.077 | 1.098 |
| Rapid measured turns/s | 3.465 | 3.490 | 3.641 |
| Measured jerk/speed, s⁻² | 1,005 | 1,005 | 992 |
| Issued jerk/speed, s⁻² | 1,989 | 2,004 | 1,966 |

The controls moved through different flights and durations. Rapid turns increased. There were five and four terminal fixture contacts respectively. Every game reached at least one return. The recorded 197 and 256 legal incoming offers included no opponent misses or fallback requests.

## Transfer outside the three recoveries

On the earlier CL1790 histories, 147 public recovery windows included three after the final attempted strike. The broad single-read rule would have fired on 46, including 40 earlier wins. The combined rule selected four including one earlier win. Movement alone selected eight and flight alone nine. Withhold each exact demonstration on its taught case and none of the three activates.

On all 72 earlier CL909, CL914 and CL1102 starts the combined rule selected five of 389 windows. Reconstruct each matched ordinary player from its earlier public update history. Play physically from serve through immediate award or fault, verifying the prior commands and observations through takeover. Of three earlier wins only CL909 start 7 kept its award. CL909 start 5 and CL914 start 23 both went out. Both prior losses remained losses. The tighter tolerances accepted exactly the two displaced wins. This test isolates the five immediate physical responses. No new complete scores are inferred for these earlier panels.

## Verification

Use the same 24 development launches and opponent as CL1790 in order. Serves add no credit. Opponent errors preserve the streak and an arm fault ends it. Reuse a prior physical game only on exact public action reproduction including the complete control sequence. Reconstruct the new optical history even then. For any divergence with no matching trajectory, run a responsive native game from serve. Compare both the actual opponent contact and incoming bounce at the first action difference. Record the first point of divergence and distinguish later learning effects. Recalculate optical gains against earlier updates and audit referee counts.

All 20,761 primary, 26,776 comparison and 2,492 older-archive commands reproduced from public observations. Twenty-three new complete native games required fresh simulation. Ten primary games reused CL1790 records. The stricter series reused a verified seven-start prefix before its compute allowance expanded. In all it reused ten CL1790 records and five primary records. The half-size rule was chosen after screening historical matches but before the first affected primary game. Complete comparison approved after seeing primary scores. The two series carry separate optical histories. The runs, score, witness and test invocations used about 822.41 CPU seconds including child processes and excluding brief inspections.

For regeneration in a separate checkout retain the three plans only in this directory. Run from the repository root. Timing and the length of the initially budgeted comparison prefix can alter hashes.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1930_sequence_guard/files.sha256
# Regeneration only
for part in screen games transfer complete score chart witness
do
  taskset -c 2 .venv/bin/python -m "scripts.continual.sequence_guard_$part"
done
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_sequence_guard.py
```
