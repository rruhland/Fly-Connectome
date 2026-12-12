# What does the movement regression leave out?

The local regression returns a linear combination of 80 nearby movement codes. Apply those same signed weights to the neighbors' camera projections at y = −1.53 m. Compare the weighted lateral position and height with the current projection. Regularization, limited coverage and nonlinear projection can all contribute to the difference.

On 1,798 ordinary approaches before 30 returns, a difference of at least 30 mm flagged 604 shots at +6 and 259 at +10. They included 38 and 32 failures respectively. Both exceeded the 180-shot budget. On the earlier flags the projected difference agreed in direction with the estimated tangential miss on 38/38 faults but also 546/566 wins. This is a comparison between two estimates derived from related inputs. Stop this trigger. [TT839](../tt839_anticipated_offset/README.md) asks whether the continuous error helps anticipate later movement geometry.

[Protocol](protocol.json) · [Summary](summary.json) · [Code](../../scripts/experimental/tt838_affine_bias.py). Run `python -m scripts.experimental.tt838_affine_bias run`. 6.2 CPU seconds.
