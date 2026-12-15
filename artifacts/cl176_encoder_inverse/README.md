# CL176 · Encoder-based speed correction did not hold the contact point

[Plan](PROTOCOL.md) · [Fit](../../scripts/continual/encoder_inverse.py) · [Native trials](../../scripts/continual/encoder_trials.py) · [Score](../../scripts/continual/encoder_trials_score.py) · [Results](results.json)

A six-tick pulse learned from 12 other launches moved the blade by about three centimetres at contact and **reduced** normal speed. On both sets the simple last-two-tick correction preserved contact and raised speed slightly, below the required .10 m/s. No intervention passed.

| Correction | Contacts | Median change in normal m/s | Median blade shift mm | Legal | Legal at all three offsets |
|---|---|---|---|---|---|
| Original pan | 17 / 11 | 0 / 0 | 0 / 0 | 5 / 1 | 2 / 1 |
| Earlier full flexion | 1 / 3 | +.080 / +.054 | 99 / 96 | 0 / 0 | 0 / 0 |
| Ideal response | 15 / 11 | −.029 / −.027 | 6 / 6 | 8 / 1 | 1 / 1 |
| Lead | 17 / 11 | 0 / 0 | 0 / 0 | 5 / 1 | 2 / 1 |
| Late | 17 / 11 | +.041 / +.022 | 2 / 1 | 6 / 1 | 3 / 1 |
| Learned from 1 | 15 / 11 | +.008 / +.009 | 10 / 9 | 9 / 1 | 2 / 1 |
| Learned from 4 | 15 / 11 | −.014 / +.012 | 12 / 7 | 9 / 1 | 4 / 1 |
| Learned from 12 | 13 / 9 | −.059 / −.043 | 31 / 28 | 5 / 1 | 1 / 1 |

The two panels are selected original contacts on high misses. Speed and displacement are computed on surviving contacts only. The scheduled target was +1 rad/s on each of three flexion joints at fixed pose. After 12 practice launches the model predicted +.135, +.634, +.719. The observed medians were −.525, +.068, +.272 and −.569, +.318, −.215. Among probes that actually changed a command, 120/144 shoulder, 0/144 elbow and 43/142 wrist pulses left every sampled angle unchanged within 1e−8 rad on the final two ticks. This response differs sharply by joint. A pooled linear estimate extrapolated from individual pulses poorly to simultaneous changes. More practice did not rescue it.

444 practice branches and 672 evaluation branches in simulation took 19.12 CPU seconds excluding imports. Practice required matched interventions on the same input. No learning from single live attempts was demonstrated. Run `python -m scripts.continual.encoder_trials_score` to rebuild the fits, validate the archived commands and recount. The encoder_trials module regenerates native observations.
