# CL833 · Fixing the response orientation preserved the nominal alignment gain

[Protocol](PROTOCOL.md) · [Orientation](../../scripts/continual/fixed_direction.cjs) · [Generation and audit](../../scripts/continual/fixed_direction.py) · [Scores](results.json) · [Checks](../../tests/test_fixed_direction.py)

**Seven of 12 first drops had active contacts two and three after visual leveling, up from three.** The comparison revisits the [CL830](../cl830_body_level/README.md) development panel. Every controller now gets the same 30 preparation reads, including zero adjustment. The CL753 direction multiplier is fixed at +1 before any command. Responses still follow each shoulder movement with the assigned sign. This removes the first-movement orientation confound. No changes to the visual estimate, controller readout or gains.

| Input | Active second | Pairs | Through four | Active / in band | Edge / open at 2 s | Speed °/s | Jerk / speed s⁻² | Reversals / moving s | Path after expiry ° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero | 8 | 3 | 2 | 15 / 7 | 10 / 1 | 13.68 | 650 | 15.65 | 1.71 |
| CL829 | 9 | 7 | 4 | 26 / 7 | 6 / 3 | 16.54 | 611 | 15.00 | 2.09 |
| Exact | 10 | 7 | 5 | 30 / 9 | 4 / 4 | 14.50 | 622 | 17.14 | 1.26 |

See [CL828](../cl828_drive_gain/README.md) for definitions. Visual alignment gained pairs on 82803, 82806, 82807 and 82812, through fourth on the first two, displacing none. Versus exact it lost through fourth on 82812. No held wait activated in four per arm. No early starts and one common missed activation on 82805. Median motion onset was 300 ms across arms.

The play-only medians passed the relative rate screen, yet total reversals rose from 11.5 to 18 with visual adjustment and to 25 with exact assistance. Worst per-offer jerk per speed was 1050, 800 and 880 s⁻² respectively. Path after expiry has unequal observation times. No smoother-motion claim. Restitution and perturbation remain associated. [CL834](../cl834_crossed_desk/README.md) crosses them independently.

Use the [CL829 environment](../cl829_gripper_reference/README.md) with CL830 observations. About 163.06 Python CPU seconds excluding Node. Labels enter only the exact control. All CL830 assistance and limitations concerning rendering, training, clearance and nominal placement apply.

```sh
python -m scripts.continual.fixed_direction generate
python -m scripts.continual.fixed_direction verify
python -m pytest -q tests/test_fixed_direction.py
```
