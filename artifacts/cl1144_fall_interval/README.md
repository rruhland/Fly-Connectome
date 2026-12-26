# CL1144 · A consistent fall time rejected some substitutions and some real drops in simulation

[Protocol](PROTOCOL.md) · [Code](../../scripts/continual/fall_interval.py) · [Results](results.json)

Each observed downward displacement allows an interval of possible onset times for a fall from rest. Intersect them separately in the two camera clocks up to the existing decision. Repeated wrist samples add no information. Use .15 held radii of position uncertainty from CL816. Compare 490.5 radii per second squared with the earlier table estimate of 436.44. A contradiction on either view only indicates that the modeled track does not fit the evidence. This offline diagnostic sends no commands.

| Existing CL1141 decisions rejected with nominal gravity | Errors | Timely genuine | Indistinguishable twins |
|---|---:|---:|---:|
| Texture | 5 / 12 | 1 / 11 | 0 / 5 |
| Light | 10 / 18 | 1 / 25 | 0 / 8 |
| Blue | 10 / 18 | 0 / 25 | 0 / 8 |

The interval check also lost two of 28 genuine CL1140 light activations and one of 23 on CL1142 light. The table estimate rejected the same number of CL1141 errors while losing three of 28 and five of 23 respectively. Do not add the veto. Unknown initial velocity, blur and perspective can look like a contradiction. The [CL1141](../cl1141_wall_challenge/README.md) twins remain indistinguishable from a genuine fall.

Run `python -m scripts.continual.fall_interval`. Python CPU 1.76 s.
