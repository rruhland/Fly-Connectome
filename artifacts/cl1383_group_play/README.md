# CL1383 · One more first-drop win on unfamiliar arms

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/group_play.py) · [Actuator](../../scripts/continual/group_actuator.cjs) · [Player](../../scripts/continual/group_play.cjs) · [Audit](../../scripts/continual/group_play_score.py) · [Results](results.json)

Test the [group response motor](../cl1382_group_response/README.md) under two quicker and two slower pitch responses crossed with shoulder and elbow order. Perturb the step response by .85 knots each way, preserving final gain, lag, command limits and recorded settling disturbance. The actuator reads the perturbation in the simulation process. The motor uses only the same body estimates, joint references and optical inputs as [CL1368](../cl1368_surface_feedback/README.md). Four fresh eight-drop development histories with changed grip, material, spin, cameras, height and a no-drop control. Verify dense camera and actuator replay, the independent response convolution and bounded joint increments. All first-drop traces for the new motor match between learning conditions.

| 32 offers | First drops / 4 | At .54 / 16 | At .61 / 16 | Hits by setup | Total |
|---|---|---|---|---|---|
| CL1368 online | 2 | 6 | 12 | 5,4,5,4 | 18 |
| New with initial body estimate | 3 | 5 | 14 | 5,5,5,4 | 19 |
| New with updated estimate | 3 | 5 | 14 | 5,5,5,4 | 19 |

Count powered hits from second contact while paddle speed exceeds .05 m/s and rise reaches 45 mm. No pairs, held activations or sustained warnings. Three missed activations each. New controllers gained 138310 and 138322, losing 138324. The first is a first-drop win. The mean response input in the slower rooms changed from .51 and .39 to .28 and .18 by drop eight, while the retained estimate stayed fixed. Identical individual wins. Fewer edge endings with initial (9) than updated (11).

Over 21.63 matched seconds the new online controller gave .601 rapid measured reversals/s vs .647 for CL1368 at median speeds 19.23 vs 18.82 and jerk per speed 494 vs 499/s². Over 21.93 s it reversed more often than its own initial-estimate version (.638 vs .502/s, speeds 19.12 vs 19.23). Different paired windows. No general improvement established. Keep CL1368. No physical measurement, motion permission or table change.

Run `python -m scripts.continual.group_play policy`, `python -m scripts.continual.native_batch group_play 0 1 2 3`, repeat with 4–7 then 8–11, and `python -m scripts.continual.group_play_score` with fresh audits. Generation 542.92 and verification 166.47 CPU seconds excluding external processes.
