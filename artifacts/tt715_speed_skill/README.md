# Can a timed joint movement change the ball's speed while preserving contact?

**Stop the pulse.** All three conditions earned 17/32 nominal returns each. Either sign could repair only one of 15 nominal mistakes. Thirty receipts produced all three departures and the median absolute radius change was only 0.59 mm. The positive pulse exceeded the negative by 0.15 m/s in only 16/30 cases. The requirements were 75% and four repairs. Evaluation took 1.24 CPU seconds. This is a cheap negative result about this shared intervention, without native claims.

An independent review counted paddle contacts on 27 of the 33 native rim faults across TT708 and TT710. Fourteen ended on the arm's own half. This motivates a separate control for forward speed, particularly where changing aim fails.

Practice once on 620 earlier TT678 arrivals in the learned TT691 body. Perturb each control and joint in opposite directions, 62,000 perturbations in 1.75 CPU seconds. Near each forecast impact time, solve for a shared drive adjustment to add 0.6 m/s of forward exit speed while penalizing changes to offset, orientation and time. At application the ordinary drive forecast selects one of nine stored pulses. No candidate search is needed. This differs from the earlier TT604 pulse by including compensation earlier in the movement and training with feedback.

The test uses TT656 nominal physics for all three conditions on the same 32 flagged TT708 approaches. A valid triple requires three measured departures. Compare positive to negative exit speed in the forward direction. Report the median absolute change in radius from ordinary across both signs. This never establishes a physical rescue in the live game.

[Protocol](protocol.json) · [Practice](fit.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt715_speed_skill.py)

```bash
python -m scripts.experimental.tt715_speed_skill fit
python -m scripts.experimental.tt715_speed_skill run
```
