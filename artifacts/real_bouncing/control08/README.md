# Control 08 · Response to short reversals

[Protocol](PROTOCOL.md) · [Nominal](nominal.json) · [Load](load.json)

The speed-only change replicated every baseline count. Acceleration alone
matched both changes in every count. It improved six of eight paired
drops and accounted for the full aggregate gain in each panel. It passed
the prespecified screen in this simulator. Hardware profile semantics,
latency, sag and force limits remain unverified.

| Role | Nominal | Load | First 1.5 s | 12–20 cm | Height MAE, mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Goal frozen 35/5 | 16 | 14 | 29 | 11 | 60.6 |
| Goal frozen 180/5 | 16 | 14 | 29 | 11 | 60.6 |
| Goal frozen 180/100 | 69 | 32 | 23 | 62 | 33.7 |
| Goal frozen 35/100 | 69 | 32 | 23 | 62 | 33.7 |
| Hold | 15 | 14 | 29 | 9 | 57.1 |
| CL694 | 44 | 24 | 26 | 31 | 47.2 |
| Goal issued | 50 | 23 | 23 | 38 | 39.1 |
| Wrong pair | 54 | 25 | 23 | 40 | 43.2 |
| Cold | 19 | 23 | 28 | 15 | 56.2 |

Speeds in °/s and raw acceleration settings apply only to the in-memory
simulation. Last five rows use 35/100. The combined count covers eight
drops. On loaded seeds 11701 and 11703 frozen Goal fell from four to one
on raising acceleration. Cold scored seven each. CL694 scored seven and
one. Early counts also fell in aggregate. High totals depend on sustained
flights in successful drops. With verified inverse updates Goal lost five
and tied three vs the frozen inverse. Wrong pairing even beat updating in
aggregate. The learned geometry and goal adjustments remain useful with
frozen table motor weights. Updating these weights still needs evidence.
On 11602 both low-acceleration runs expired at tick 110, and on 11703
cold expired at 236. The harness held the last requested reference.

Reproduce using the [Control 07 environment](../control07/README.md)
and `python -m scripts.bouncing.profile_score --factorial nominal load`.
The test does not authorize or configure any physical settings.
