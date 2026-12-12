# Training on two quick returns to the right

[Plan](protocol.json) · [Training history](fit.json.gz) · [Result](summary.json) · [Source](../../scripts/experimental/tt979_common_stroke.py)

Of the six TT978 failures that defeated every intervention, five projected at most 17 frames to y = −1.50 m when the camera first observed y at or below 0.10 m. The arm was already moving toward the ball. All five had paddle contact. This is a group selected after inspection.

Using only the first two of those five, train a common feedback drive by varying the first 20 frames of each original drive. Rank on the number of failures and the worse of the two departures. Four rounds of 24 new changes from each starting movement produced zero legal awards on either training case. No testing on the other seven triggered shots. The pooled search alone cannot say whether each shot admits an individual repair.

Run `python -m scripts.experimental.tt979_common_stroke run` with the pinned plan. Training cost 7.7 CPU seconds.
