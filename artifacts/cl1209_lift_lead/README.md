# CL1209 · The paddle can arrive on time while moving down

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/lift_lead.cjs) · [Trial](../../scripts/continual/lift_lead.py) · [Replay](../../scripts/continual/lift_lead_score.py) · [Results](results.json) · [Tests](../../tests/test_lift_lead.py)

Of 21 powered second contacts in [CL1199 guided](../cl1199_frame_play/README.md), four never made a third contact. Ten made one without powering the ball. For those ten, median timing bias was +1 ms on first forecast and −5 ms on last forecast. At impact median upward speed was −7 mm/s and the estimated median requirement was +144 mm/s. Time since second contact was 234 ms vs 332 for the seven successes. These are conditional measurements. The speed needed at a particular physical contact uses simulation truth for diagnosis only.

We advanced desired velocity by one control exchange, at most half the remaining time, once the third contact was cued. The controller still issues one current increment. The alternative advanced both angle and velocity. Each condition had the same four simulated installations with 32 releases, four held descents, changed and restored grip, setup from a still, and ongoing optical grip updates. A powered hit requires over 50 mm/s and at least 45 mm rise. Pairs and triples start on the second contact.

| Condition | Powered seconds | Pairs | Triples | Total hits | Median / best run |
|---|---:|---:|---:|---:|---|
| Original | 21 | 7 | 3 | 35 | 1 / 5 |
| Velocity | 21 | 7 | 3 | 33 | 1 / 5 |
| Both | 21 | 8 | 1 | 31 | 1 / 4 |
| Velocity, joint fit frozen after setup | 20 | 7 | 3 | 31 | 1 / 4 |
| Original, joint fit frozen after setup | 20 | 5 | 2 | 30 | 1 / 5 |

On 17 common third contacts, median speed rose from 25 to 59 and 91 mm/s. Matched rapid turns fell from 2.29 to 2.22/s for velocity and from 2.31 to 1.75/s for both. Jerk per speed changed from 702 to 720 and 698 respectively. Advancing both gained pair 119917 but lost triples 119912 and 119935. Velocity lost two later hits. Against the same shift frozen, continued joint updates gained two hits but lost triple 119921. Two of four powered seconds on initial releases, five hits on eight grip switches and one missed activation in every condition. No held start or sustained preparation flag. Some runs still open at two seconds. **Reject both timing changes.**

The replay reconstructs the two time constraints separately, including the zeros after the velocity deadline. Python CPU 594.92 s including simulation and replay, excluding Node. Use the CL1199 environment.

```sh
python -m scripts.continual.native_batch lift_lead 0 1 2 3
python -m scripts.continual.lift_lead_score
```
