# CL589 · Where the vertical association changes sign

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/vertical_scope.py) · [Verifier](../../scripts/continual/vertical_scope_score.py) · [Evidence](results.json) · [Tests](../../tests/test_gravity_axis.py)

Center both variables separately in each archive and test the CL588 coefficient. The baseline predicts that group's mean. Both use retrospective means. Errors concern surface velocity variation, in squared m/s. Neither estimates effects of intervening on an action. The held-out groups had no shared launch IDs with training. The two rotated archives are small.

| Archive | Successes | Slope in archive | Mean only | CL588 | Reversed |
|---|---:|---:|---:|---:|---:|
| Stock, used for fit | 104 | −.035 | .01987 | .01918 | .02478 |
| Later, used for fit | 52 | −.035 | .01813 | .01721 | .02481 |
| Sweep, used for fit | 65 | −.085 | .06995 | .06555 | .07826 |
| Grip 87 | 10 | +.080 | .01992 | .02483 | .01743 |
| Grip 88 | 15 | −.095 | .03047 | .02612 | .03813 |
| Recent online CL540 | 50 | −.042 | .02079 | .01941 | .02680 |
| First 12 games | 24 | −.020 | .01950 | .02008 | .02399 |
| Last 12 games | 26 | −.069 | .02184 | .01843 | .02936 |

Extracted optical encounters and encoder surface motion without departing velocity labels. The cumulative recent slope after games 1, 4, 12 and 24 was −.055, −.027, −.020 and −.042. The reversal on one grip and the early-half regression rule out the broad claim under the protocol. Grip, initial state distribution and actions vary together. We cannot identify which caused this.

Run `python -m scripts.continual.vertical_scope_score`. Primary implemented and verified this study. Reported CPU seconds were 0.27.
