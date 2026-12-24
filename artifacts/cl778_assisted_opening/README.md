# CL778 · Extra lift on one assisted approach carried into later strikes

[Protocol](PROTOCOL.md) · [Offline teacher](../../scripts/continual/assisted_opening.py) · [Intervention](../../scripts/continual/assisted_opening.cjs) · [Verifier](../../scripts/continual/assisted_opening_score.py) · [Results](results.json)

**The assisted change gained four sequences through the fourth contact and displaced none against the original.** Three of these extra successes were on the flexible blade. Against a teacher targeting the original speed it gained four and displaced one. Both net gains stayed at +2 after removal of the strongest release. All 16 second contacts remained active under all three conditions.

| Variant | Pairs | Through fourth | Active hits | 140–180 mm | Settled / edge / open | Terminal near Ready |
|---|---:|---:|---:|---:|---:|---:|
| CL761 gradual | 11 | 7 | 37 | 0 | 10 / 6 / 0 | 2 |
| Teacher, original speed | 13 | 8 | 40 | 0 | 8 / 7 / 1 | 3 |
| Teacher, added speed | 15 | 11 | 51 | 3 | 8 / 5 / 3 | 1 |

The [CL776](../cl776_strike_margin/README.md) median requested increase was 140 mm/s. The teacher predicted +110 and actual median paired change was +98. Median paired second rise increased by 26 mm. Group medians of second and third rise were 96 / 77, 92 / 71 and 116 / 94 mm. The extra-speed arm reached five consecutive active hits at best before cutoff. No additional vertical impulse. The .70 law, passive first rebound, permissions, camera conditions, repeated disturbance or zero, actuator order and blade match each [CL775](../cl775_launch_energy/README.md) original.

For each start, use the exact second impact time, actual nominal actuator and blade dynamics, and the requested change derived from paired simulations in hindsight. A constrained least-squares teacher balances speed, pitch, smoothness, effort and final pose. Intervene only on three pitch joints from the public provisional opening to the original collision. All 134 requests per teacher were delivered within rounding. No teacher writes after the actual second hit. The other axes and subsequent motion remain under the original direct actor, receiving the actual commands and newly rendered frames. The verifier checks the histories before intervention, plan reconstruction and entire reissued trajectory. Each run ends after two seconds with no carried memory. This diagnoses accessible movement with privileged information.

Measured reversals per moving second were 17.10, 16.88 and 16.99. Jerk per speed was 690, 685 and 648 s⁻² at 15.67, 15.30 and 16.97°/s. The extra-speed teacher increased full-size writes from 433 to 546 and median travel after expiry from 1.58° to 1.77°. No new hardware, waiting-only or retention trial. [CL779](../cl779_free_motion/README.md) attempts unassisted movement. [CL781](../cl781_cross_blade/README.md) checks whether separate blade-specific plans are essential.

Use the CL775 environment. About 103.46 Python CPU seconds excluding Node.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.assisted_opening "$k"
done
python -m scripts.continual.assisted_opening_score
python -m pytest -q tests/test_assisted_opening.py
```
