# CL200 · The flat-face model breaks down at the rim

[Protocol](PROTOCOL.md) · [Diagnostic](../../scripts/continual/impact_contrast.py) · [Record](results.json)

Take the difference in exit velocities for every win and contacting fault on the same arrival. Give each arrival the same weight. Split a 1.935-gain reflection into changes due to face projection, center velocity, rotation, lever arm and incoming velocity by the exact midpoint product identity. The remainder includes edge contact, tangential impulse, load, spin and solver effects. Its share is the dot product with the measured difference divided by total squared difference. There can be cancellation. These are descriptions of realized contacts, with no assertion that components can be changed independently.

| Sample | Arrivals / pairs | Mean radius win / fault, mm | Face share | Center speed share | Remainder |
|---|---:|---:|---:|---:|---:|
| Practice | 66 / 502 | 45.7 / 75.3 | 8% | 6% | 88% |
| A | 18 / 154 | 50.7 / 70.7 | 8% | 6% | 86% |
| B | 24 / 223 | 47.7 / 68.7 | 15% | 5% | 79% |
| A both within 70 mm | 11 / 36 | 45.8 / 50.1 | 44% | 57% | −0.3% |
| B both within 70 mm | 16 / 80 | 43.0 / 47.7 | 72% | 34% | −3.7% |

Across all contacts no component clears the 30% threshold on both separate groups. Holding preparation fixed leaves 91% and 77% remainder. Exclude 661, 135 and 155 attempts without measured contact and separation respectively, all faults. Projecting the actual exit without spin agreed with 462/472, 116/118 and 158/164 awards. CL199 lacked equivalent instrumentation.

On interior contacts the overlap fraction at the first solver step and its square reduced median absolute normal prediction error from .117 to .089 m/s and .129 to .082 beyond a closing speed regression fitted to practice. This sensitivity calls for a repeatability test. The solver phase is unavailable to the player. [CL201](../cl201_repeat_contact/README.md) tests the rim and repeatability separately.

Recount with `PYTHONPATH=.:src .venv/bin/python -m scripts.continual.impact_contrast`. CPU .35 seconds. Native observations stay in this offline analysis.
