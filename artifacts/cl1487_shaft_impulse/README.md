# CL1487 · The impulse alone left the normal direction ambiguous

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/shaft_impulse.py) · [Results](results.json) · [Tests](../../tests/test_impact_frame.py)

**Failed all four sign checks.** Unlike the roll measurement, the component toward the handle needs a choice of which side of the racket is up. Squaring the complex projection in [CL1486](../cl1486_impact_frame/README.md) leaves two equally good solutions. Taking the principal half-angle selected the opposite face from the one up during bouncing.

| Roll, imposed tilt in radians | Readable of 16 | Median of first three | Median of all |
|---|---:|---:|---:|
| 0, +.10 | 12 | −.104 | −.099 |
| 0, −.10 | 15 | +.089 | +.089 |
| +.075, −.075 | 15 | +.064 | +.063 |
| −.075, +.075 | 12 | −.080 | −.073 |

Use public [CL373](../cl373_tool_frame/README.md) histories. Compute the axis perpendicular to both plane basis vectors, resolve the jump sign with the inferred reference and subtract the training median of −.01954 rad. The first implementation interchanged sine and cosine on the axial component, giving a spurious baseline of −.584 rad. We corrected the projection to be orthogonal and reran all rows. A cross-product unit test covers the convention. The table reports the corrected projection with the original facing assumption. The attempted solution remains rejected. The protocol prohibited advancing this failed estimate to active play.

[CL1488](../cl1488_ready_normal/README.md) introduces an independent orientation datum, a public joint reading with the paddle known to face upward. It includes new physical settings for testing after that assumption. Run `python -m scripts.continual.shaft_impulse` following CL1486 in a disposable checkout with this result absent. CPU 1.31 s plus 1.07 for the initial projection.
