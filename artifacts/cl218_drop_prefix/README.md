# CL218 · The four-change table signal weakens on the first drop

[Plan](PROTOCOL.md) · [Experiment](../../scripts/continual/drop_prefix.py) · [Record](results.json)

The CL216 normal table dynamics model chose the right wrist scale for **22/32 changed and 8/16 unchanged** simulated drops. This missed the predeclared 12/16 per changed catalog and 14/16 unchanged gates. The 16 CL197 starting states are crossed with three interfaces. The first four commands matched each historical unaltered sequence exactly. These are 48 short prefixes, with no ball contact yet.

| Method | Catalog A changed /16 | Catalog B changed /16 | Normal /16 |
|---|---:|---:|---:|
| 103 table strokes | 11 | 11 | 8 |
| One table stroke | 0 | 0 | 16 |
| Peak speed | 8 | 8 | 0 |
| Capped pursuit | 7 | 8 | 1 |
| Known initial wrist angle | 16 | 16 | 16 |

There was motion to measure. The reported roll span over four control intervals ranged from .048 to .117 rad, median .092. In the original games of keep-up the first contact occurred 179–235 ms after release. A decision after four controls and one extra control for processing would still leave at least 95 ms. All 16 higher ratios were recognized but only six lower ones. Ordinary calibration was often misread as high. The arm configuration, motion, load, actuator gain and delay differ from practice. This comparison does not isolate their individual effects.

The nominal reset angle is publicly specified and differs from the interface pivot by about .049 rad. At this exact physical start the rounded reported angle alone is an excellent diagnostic. That control assumes a reproducible known starting posture. No such guarantee for the physical arm. Do not claim model superiority or use these seeds to tune inference. [CL219](../cl219_table_anchor/README.md) instead checks whether the last table observation survives the switch.

Run `python -m scripts.continual.drop_prefix SLOT` for slots 0 through 3, then without a slot. 16.02 CPU seconds excluding initial imports.
