# CL1372 · Check whether a movement resembles earlier experience

[Protocol](PROTOCOL.md) · [Reader](../../scripts/continual/motion_novelty.py) · [Bank](openings.json) · [Evaluation](../../scripts/continual/motion_novelty_score.py) · [Results](results.json)

On each first visible rise, compare three issued pitch targets and current pitch encoder displacement from activation against 89 openings in the CL1371 practice histories. The 90th percentile of nearest distances across distinct sessions was .653 in the 12-dimensional space of angles in degrees. In units of that scale, weight a memory at distance d by 1/(1+(d/2)⁴). Use the nearest practice weight for the frozen forecast. The rest goes to earlier camera outcomes weighted by similarity, with one passive estimate as prior. The passive reference assumes two .60 rebounds from a stationary face and the first observed gap as a drop height proxy. Adaptation changes forecasts after each measurable flight. It cannot certify physical contact.

| Later mean absolute error, mm | Frozen | Running mean | Local | Novelty alone | Pooled feedback | Adaptive |
|---|---:|---:|---:|---:|---:|---:|
| Desk 65 apparent | 54.60 | 8.15 | 6.95 | 8.86 | 8.19 | 7.08 |
| CL1296 | 19.18 | 29.92 | 33.46 | 19.80 | 19.46 | 19.54 |
| CL1327 | 14.22 | 15.02 | 13.07 | 9.95 | 11.13 | 10.48 |
| CL1343 | 6.61 | 7.93 | 15.06 | 7.02 | 6.71 | 6.85 |
| CL1368 | 11.82 | 13.56 | 16.98 | 12.26 | 11.92 | 11.66 |
| CL1321 | 20.84 | 27.84 | 30.78 | 20.81 | 20.94 | 20.96 |
| CL1358 | 12.38 | 12.90 | 16.59 | 13.24 | 12.50 | 12.61 |

Mean transfer weight .007 for the recorded arm vs .712–.982 across simulated panels. The first Desk 65 prediction changed from 87.3 to 24.2 mm vs an apparent 27.1. Most of the gain came from recognizing a different opening and using the passive prior. On seven later recordings, the advantage over the running mean survived removing the largest gain by just 1.35 mm in total. At assumed delays of 10 and 70 ms adaptive errors were 5.89 and 8.74 vs 6.04 and 10.49 for mean. The local-only comparison did slightly better here but lost substantially in five simulated panels. Reusing the same familiar setups limits inference.

**Interruption.** After four Desk records, insert all eight attempts of one simulated room, then replay records 55–58. Across six panels, averaging four interruptions each, adaptive return error was 6.44–6.50 mm vs 8.58–15.46 with pooled feedback. The same four outcomes are reused. Reversing the order, simulated return beat frozen transfer clearly only on CL1327. This measures interference in prediction only. See [broader checks](../cl1373_rise_transfer/README.md).

Run `python -m scripts.continual.motion_novelty_score`. CPU 7.71 s.
