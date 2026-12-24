# CL890 · Optical revisions gave the wrong strength of speed correction

[Protocol](PROTOCOL.md) · [Chronological estimator](../../scripts/continual/arrival_covariation.py) · [Results](results.json) · [Tests](../../tests/test_lift_credit.py)

**Do not change the acceleration request.** Learn how much faster the ball will be if it arrives late from earlier estimates corrected by subsequent camera readings. This could inform how paddle speed should vary around the estimated impact. [CL856](../cl856_contact_sensitivity/README.md) assumed two different time and speed relationships. Independent challenge from bounce_bottleneck suggested learning this relationship directly.

Use the first provisional request with five exchanges remaining or more for the second and third contacts of [CL869 plain](../cl869_rebound_power/README.md). At the next confirmed transition update from the last optical arrival and incoming speed estimate. Fit a running slope across drops within each room. Public observations alone update the slope. Separately reconstruct actual downward speed from the prior outgoing vertical velocity and gravity applications at 600 Hz. Allow for the initial 15-read offset between the actor and simulation clocks. The eventual time error enters evaluation only. A deployed actor cannot know it when requesting movement.

| Error in speed residual, m/s | Learned | Gravity / 2 | Reversed slope | Zero |
|---|---:|---:|---:|---:|
| Later camera estimates | .0817 | .1124 | .0936 | .0759 |
| Independently reconstructed incoming speed | .0562 | .0510 | .1216 | .0875 |

Of 24 offers, 20 activated. Those supplied 20 second and 19 third requests. All 39 received labels. Both of the first two proposals in each room preceded the first completed correction. The table uses 31 later proposals across 16 offers, equally weighting offers. The learned comparison failed both checks. [CL892](../cl892_moving_deadline/README.md) examines why deadlines appear early.

Run `python -m scripts.continual.arrival_covariation` after CL869. Python CPU 1.29 s.
