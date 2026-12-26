# CL1285 · Use the stationary image to retrieve a learned mapping

[Protocol](PROTOCOL.md) · [Code](../../scripts/continual/view_return.py) · [Tests](../../tests/test_camera_gaps.py) · [Results](results.json)

Take four drops from A, four from B, then the remaining four from A and four from B. Repeat over four pairs of simulated histories in each comparison. Use a stored model if its initial held paddle center is within ten pixels, choosing the closest. Start a new model otherwise. Report average hidden-center distance in pixels using CL1284 masks. The separate-source diagnostic uses the true stream identity. Each stream can itself change pose and camera relationship.

| Comparison | Return subset | Used | Reset | Single | Retrieved | Separate source |
|---|---|---:|---:|---:|---:|---:|
| CL1164 / CL1186 | First after return | 8/8 | 2.03 | 1.81 | 1.67 | 1.44 |
| Same | All return drops | 31/32 | 2.81 | 2.62 | 2.44 | 2.41 |
| CL1186 / CL1272 | First after return | 8/8 | 1.65 | 1.37 | 1.31 | 1.45 |
| Same | All return drops | 29/32 | 2.25 | 2.06 | 1.95 | 2.03 |

The first comparison assigned 15 activations to a model started on the other source. The second had none, yet lost to a single model on two of four pairs. On single histories, the method worsened later error in four panels by .006–.060 pixels and improved CL1186 by .106. The held center can shift with the preparatory pose or overlap across sources. Keep the simpler CL1284 default. Stream identity cannot establish which underlying component changed. This is an image retention test only.

Run `python -m scripts.continual.view_return`. CPU 5.55 seconds.
