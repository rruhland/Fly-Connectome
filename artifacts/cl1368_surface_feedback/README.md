# CL1368 · Smoother motion and better weak rebounds, still no sustained play

[Protocol](PROTOCOL.md) · [Sessions](../../scripts/continual/surface_feedback.py) · [Player](../../scripts/continual/surface_feedback.cjs) · [Verification](../../scripts/continual/surface_feedback_score.py) · [Results](results.json)

Run the [weak motor](../cl1367_surface_motor/README.md) on the four short development setups with fresh camera and encoder feedback. Each gets eight drops and one no-drop hold. In both conditions the player uses current visual timing and keeps learning from its movements. For the three pitch axes the initial condition retains the body response at first activation. The online condition takes the latest estimate at each activation. No surface selector, new probe, hidden label or travel classifier in the player. All four first-drop traces match exactly. Independent replay checks the arm, feedback and joint commands.

| 32 offers each | Powered second hits | Followed by a powered third | Total powered hits after first contact | On .54 / 16 | Missed activations |
|---|---:|---:|---:|---:|---:|
| CL1358 base | 18 | 1 | 19 | 4 | 1 |
| CL1339 | 18 | 1 | 19 | 2 | 0 |
| CL1362 unprojected | 17 | 1 | 18 | 3 | 1 |
| Weak, initial response | 18 | 0 | 18 | 2 | 0 |
| Weak, updated response | 19 | 0 | 19 | 5 | 1 |

All players achieved two powered hits on four first drops and two on four second drops. No held starts, sustained warnings or powered triples. A powered hit requires paddle speed over .05 m/s and rise of at least 45 mm. Counts stop at the first failure after initial contact.

- Updating the body estimate gained 133004, 133021 and 133023. On the two predicted gains, second rise changed from 43.3 to 48.0 mm and 38.9 to 47.0 mm. The wrist response input changed from .585 to .351 and .575 to .358. The original CL1330 replay used .376 and .328. Earlier actions also change later camera history. This comparison measures the overall effect of learning and using the updated estimates.
- Lost 133013 (no activation) and 133014. Against CL1358 the only extra second hit was 133021 and the lost third was 133031. No overall increase in powered hits.
- Over 22.37 matched active seconds vs CL1358, rapid measured reversals fell from 1.207 to .268/s and median jerk per speed fell from 538 to 485/s². Median speed rose from 18.05 to 18.80. The initial version also reduced reversals vs CL1358 to .312/s over 22.47 seconds. Comparing updated vs initial directly gives .444 vs .533/s over 22.50 seconds. Most of the improvement came from the motor itself. Each comparison uses its own common intervals.
- Active travel still exceeded the recorded three-step range during 138 of 558 learned and 17 of 121 fallback intervals online. Recovery in the four hold records still had two rapid reversals, the same total as CL1358. These simulated measurements cannot establish physical smoothness or safety.

Keep as a smooth comparison. The test missed the predeclared play criterion. Repeated use of these rooms and small margins around 45 mm limit generalization. Preserve the earlier player. No sealed results or change to a physical controller.

Rebuild with `python -m scripts.continual.surface_feedback policy`, `python -m scripts.continual.native_batch surface_feedback 0 1 2 3`, repeat with 4–7, then `python -m scripts.continual.surface_feedback_score`. Use new audit files after regenerating sessions. CPU 326.66 seconds generation and 108.98 seconds verification excluding external processes.
