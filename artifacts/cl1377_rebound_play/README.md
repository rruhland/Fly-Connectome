# CL1377 · Learning the slow rebound from a prior drop

[Protocol](PROTOCOL.md) · [Observation](../../scripts/continual/rebound_lesson.py) · [Setup](../../scripts/continual/rebound_play.py) · [Player](../../scripts/continual/rebound_play.cjs) · [Verification](../../scripts/continual/rebound_play_score.py) · [Results](results.json)

Four fresh development histories, eight drops and one hold each. [CL1375](../cl1375_speed_loss/README.md) changes restitution by +.14 or −.08 on slow impacts while keeping fast response at .605 or .625. Reverse the change on drops 3–5 and change grip on 4–6. Vary spin, drop height, optics, body and motion noise. The starting slow condition is coupled to the actuator family across rooms, so use paired within-room comparisons. These laws are sensitivity tests.

From a completed drop the learner fits the second low using side images, the held ball radius, nominal 40 ms camera age and local encoder travel. Use (departure speed − face speed) / (face speed − approach speed) with signed velocities, clipped to [.51,.73]. Keep the last estimate if missing. Begin at .62. Use this scalar to modulate the [CL1376](../cl1376_rebound_context/README.md) pitch motor at next activation. All variants still update their body estimate and use current vision. The controls substitute .62 or reflect the estimate around .62. No simulator labels. Replay verifies the physical and camera histories, lessons, commands and identical first trials.

| 32 offers each | Powered seconds | With powered third | Total after initial impact | Four first drops | Eight changes | 20 repeats |
|---|---|---|---|---|---|---|
| Carry | 27 | 11 | 38 | 5 | 8 | 25 |
| Neutral | 28 | 12 | 40 | 5 | 10 | 25 |
| Reflected | 28 | 7 | 35 | 5 | 11 | 19 |

Count consecutive powered hits after contact one, requiring upward paddle speed above .05 m/s and at least 45 mm rise. One missed activation each. No powered triple, held start or sustained warning. Carry extracted 31 lessons. All ten high repeats started with a saturated high estimate. Five of ten low repeats were above .62. The two losses vs neutral were both on restoration at drop six, losing the third on 137706 and second on 137715. Rapid measured reversals were 2.258 vs 3.154/s for neutral at median speeds 19.27 vs 18.12 over 27.9 matched seconds.

Stop the expansion. The shared motor is tested in [fixed-history diagnostics](../cl1379_response_choice/README.md) only. See the [earlier-panel regression](../cl1378_constant_check/README.md) before considering any motion improvement.

Run `python -m scripts.continual.rebound_play policy`, then `python -m scripts.continual.native_batch rebound_play 0 1 2 3`, repeat with 4–7 and 8–11, then `python -m scripts.continual.rebound_play_score`. Use fresh audits after changing histories. CPU 610.20 seconds generation plus 221.94 verification, excluding external processes.
