# CL1423 · Recover wrist observations without changing timing limits

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/wrist_queue_images.py) · [Replay](../../scripts/continual/wrist_queue.py) · [Results](results.json)

**Keep this offline.** Processing all already-delivered wrist marks for continuity and displacement recovered three simulated release decisions. The same change introduced two new acceptances on synthetic substitutions. No grant, control output or timing limit changed in the player.

| Slow acquisition | Latest paired wrist | All delivered wrist |
|---|---:|---:|
| CL1421 drops detected | 29/32 | 32/32 |
| Before first contact | 27 | 29 |
| CL1421 held activations | 0/4 | 0/4 |
| New challenge drops detected | 18/32 | 21/32 |
| Before arrival | 14 | 17 |
| Adversarial acceptances | 19/80 | 20/80 |

- The original matches every CL1421 decision. The queued version keeps the original lock and clearance, 85 ms continuity, 60 ms onset agreement, both fall envelopes and visual acceleration checks. Wrist observations count only after their simulated delivery time. No interpolation, second chance or future samples.
- Paired input skipped intermediate marks on 142013 and 142026. Earlier onset on 142023 brought the clocks within 33 ms. New decisions led contact by 40, 0 and 80 ms respectively. No measured bounce gain follows from a replayed decision.
- Eight independent camera scenes include a stationary hand, a carried ball, falling hand, hidden hand, slip, distractor and four altered trajectories. These last four displace the ball by 10–70 mm over 64 ms to mimic substitution. Their visual evidence overlaps a real downward throw. Both variants accepted two hidden-hand cases and neither accepted a normal carry. Queuing gained three ordinary releases and accepted two new substitutions at 10 and 30 mm on 142306 while blocking one 50 mm case on 142305. A zero-offset duplicate in each scene exactly matched the original drop and is excluded. This is a challenge set with deliberately ambiguous negatives, not an estimate of real incident frequency.

Run `python -m scripts.continual.wrist_queue_images` then `python -m scripts.continual.wrist_queue`. Generation 179.70 CPU s, analysis .24 s.
