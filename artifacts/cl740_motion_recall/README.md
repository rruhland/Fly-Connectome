# CL740 · Prior motion helps prediction, with weak evidence for early identification

[Protocol](PROTOCOL.md) · [Memory](../../scripts/continual/motion_recall.cjs) · [Replay and diagnosis](../../scripts/continual/motion_recall.py) · [Results](results.json)

**Stop before using this library for control.** The first six active predictions on later offers improved 15.7% against resetting and 16.3% against the frozen prior. Scrambling previous joint identities came within 1.2% on joint error and slightly improved projected vertical error. A simple pool was nearly as good early. Full-offer error shows a larger difference from scrambled. These results measure prediction given the actual commands.

| Model | Early joint error, ° | Early vertical error, mm/s | Full joint error, ° | Full vertical error, mm/s |
|---|---:|---:|---:|---:|
| Frozen | .0498 | 16.85 | .1731 | 58.67 |
| Reset | .0495 | 16.07 | .0685 | 22.11 |
| Pooled | .0431 | 11.80 | .0861 | 22.93 |
| Separate histories | .0417 | 11.64 | .0562 | 17.51 |
| Scrambled histories | .0422 | 11.54 | .0678 | 18.86 |

Early columns average twelve later active offers. Full columns average all fourteen active offers. The two missing starts belong to the same release and supply no pitch changes. On the first active offers after body swaps, early joint error was .0429° vs .0455° reset and .0417° scrambled. With the same body it was .0406° vs .0534° and .0427°. Only two histories of eight releases each, replayed from CL739. A common experimenter-selected grouping separates rigid and flexible histories. No condition label enters the memory. The perturbation sign changes once. Restoring after a change is represented here. Realistic long-term retention is untested.

Observe the joint difference from the previous read, score each response before updating and learn from all available changes, including holds. Predict from prior increments, using quantized encoders. Project differences through the nominal vertical lever. The mixture keeps an undeformed copy of each completed active offer's fit, updating temporary copies on current movement. Include a fresh candidate every time. Weights use bounded squared error with .09° scale and .94 decay. The scrambled control rotates the historical models only. A zero-motion offer adds no model. Save and reload statistics between offers, clearing pending motion at these fresh stationary starts. This short library has no eviction rule.

## Displaced second hits

The four lost seconds began the final upward command 93–100 ms before impact. At a read two to three exchanges before impact, the estimated times were within 3–7 ms. Applying the learned coefficients to the **actual subsequent commands** at the real impact time gave estimated speeds of 175–189 mm/s. Actual local speeds were −3 to 33 mm/s. Substituting the separate-history response reduced the conditional estimates to 97–111 mm/s. The nominal unperturbed linear approximation with blade dynamics gave 13–131 mm/s. These retrospective calculations use hidden times and completed commands for diagnosis only. Position on the face, nonlinear motion, substep alignment, the measured disturbance and blade effects all matter. Even perfect command-conditioned joint prediction cannot establish impact speed for an unknown tool.

```sh
OPENBLAS_NUM_THREADS=1 python -m scripts.continual.motion_recall
python -m pytest -q tests/test_motion_recall.py
```

About .51 Python CPU seconds excluding Node. No hardware or control changes.
