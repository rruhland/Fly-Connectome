# TT1032 · Robustness to motor variation and individual launches

On the same TT969 practice roster, the fixed readout saved eight misses without losing a win. All eight saves survived four small motor perturbations. One perturbation spoiled one existing win. [Transfer to TT994](../tt1033_stroke_transfer/README.md) failed.

The [fit](../../scripts/experimental/tt1032_blended_stroke.py) compared two phase programs, two target-plane movements and their equal blends in each optical class with at least two faults. A candidate needed two or more nominal saves, no nominal losses and a positive mean benefit after dropping any one training game, charging twice for a lost win. This measures sensitivity to individual launches on the training set. Candidate generation saw those same games.

Both fast groups retained phase programs. Wide left selected a whole movement aimed at the forward plane. Other groups retained the original. None selected the equal blend.

[Protocol](protocol.json) · [Results](summary.json) · [Frozen policy](policy.json)
