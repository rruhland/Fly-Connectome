# CL861 · Fresh wrist feedback extended four runs and shortened one

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/wrist_return.cjs) · [Simulation](../../scripts/continual/wrist_return.py) · [Replay](../../scripts/continual/wrist_return_score.py) · [Scores](results.json) · [Tests](../../tests/test_wrist_return.py)

On the 12 [CL857](../cl857_host_delivery/README.md) development drops, fit a line to the held and falling wrist marks. After the ball appears to rise, use the horizontal residual, apparent radius, recent trend and encoder-based camera motion estimate to revise the joint roll request through the table inverse. The initial descent supplies a relative origin. Keep the assisted tilt adjustment, supplied ball radius, existing pitch adaptation, authorization and fitted host availability in every comparison. Reconstruct delivered marks, reissue commands, check native desk contacts and reapply the actuator to the same commands. All original actions matched CL857 through two seconds.

| Wrist observation | Active total | Near 16 cm | Pair / fourth | Runs ≥8 | Median / best run |
|---|---:|---:|---:|---:|---:|
| Original | 56 | 28 | 9 / 5 | 2 | 2 / 17 |
| First descent line | 107 | 65 | 9 / 6 | 4 | 2.5 / 47 |
| Image midpoint | 151 | 111 | 9 / 7 | 2 | 3 / 86 |
| Reversed line | 40 | 19 | 9 / 5 | 1 | 2 / 11 |

Every role missed two drops. Zero activations during six waits per role. The first descent line gained four hits on 85401, 30 on 85404, 17 on 85408 and four on 85414. It lost four on 85405. Removing its largest gain left +21. Flexible blades supplied 43 of 51 net hits. The midpoint result includes one run on 85417 still active at the 30 s cap. Its counts are lower bounds. That run alone provided 84 of the 95 extra hits over original. The line failed the comparison to this simpler input. No established advantage for learning the line.

Against original, median whole-arm jerk per speed went from 594 to 599 and turns per moving second from 15.17 to 16.50 in the first two seconds. In nine shared expiries, median excursion over 500 ms went from .081° to .121° and turns from three to four. **Failed settling.** The simplified outer joint response and [optimistic wrist availability](../cl862_wrist_evidence/README.md) limit transfer. No hardware or deployment claim.

Use CL857 dependencies. Run `python -m scripts.continual.wrist_return` then `python -m scripts.continual.wrist_return_score`. Generation took 415.10 Python CPU seconds, final verification 44.17 excluding Node and tests.
