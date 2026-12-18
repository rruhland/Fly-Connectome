# CL453 · A single deflection reveals apparent wrist offset

[Plan](PROTOCOL.md) · [Estimator](../../scripts/continual/effect_mount.py) · [Scores](results.json)

Reconstruct the outgoing velocity from the first predicted return of the new arc, reflecting vertical speed. Compare the velocity change against the table-trained tool normal and wrist derivative at the estimated encounter. Keep the signed angle in this plane. The monitor reads camera tracks and joint history, without access to simulator contact events, blade images, installation labels or rewards. All nine archived action sequences matched exactly.

The CL445 nominal, −3° and +3° estimates were −0.073°, −3.011° and +2.868°. CL446's −2° gave −2.010° and −1.867°, and +4° gave +3.821° and +3.822°. The two CL442 nominal cases gave −0.068° and −0.246°. The first estimate arrived at ticks 19–23, about 0.32–0.38 seconds after release. Pass to [movement](../cl454_one_contact/README.md).

This assumes a predominantly normal impulse, near-symmetric ascent and descent under gravity, known timing and a single rotation axis. Friction, spin, moving equipment, poor sensing or a changed ball may appear to change the tool. The records are familiar and include a visible next arc. Run `python -m scripts.continual.effect_mount`. Primary, 0.32 CPU seconds.
