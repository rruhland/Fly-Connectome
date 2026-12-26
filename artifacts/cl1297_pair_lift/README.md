# CL1297 · Short flights leave little room for another lift

[Protocol](PROTOCOL.md) · [Search](../../scripts/continual/pair_lift.py) · [Results](results.json)

A search with exact future knowledge balanced the weaker of the two rises after the second and third contacts. **No pair reached 45 mm on both lifts.** Changing the endpoint alone did little. In the best earlier edit the third rise reached 43.15 mm. These results apply to the CL1293 sliding challenge and a finite search initialized from [CL1294](../cl1294_sliding_impact/README.md). They cannot rule out different solutions or longer rallies on the real equipment.

| Editable movement | Powered second / 32 | Also touched a third time | Median third rise, mm | Best, mm | Mean squared command second difference |
|---|---:|---:|---:|---:|---:|
| CL1294 retained | 16 | 12 | 25.36 | 40.95 | 4.00 |
| After second hit | 16 | 12 | 25.71 | 41.63 | 4.00 |
| From activation | 14 | 12 | 25.83 | 43.15 | 4.95 |
| From activation, endpoint free | 15 | 13 | 25.57 | 43.08 | 4.34 |

Third rise conditions on both earlier success and surviving to another contact. No subsequent contact could reflect an edge departure or settling. One missed activation stays in the denominator. Late search preserves the prior commands for starts lacking a powered second. Earlier searches can trade away a single to improve the minimum rise. The archived stop, absolute and relative limits, speed and acceleration all remain fixed. No pairs appeared in open-loop replay after reversing or removing the shoulder disturbance or reducing spin 15%. Stop this trajectory family.

Run `python -m scripts.continual.pair_lift`. Worker CPU 37.56 s.
