# Does starting practice at the first command help?

Moving takeover to onset gave **nine** legal examples on 20 earlier faults, **one** robust to the perturbation criterion. The [same search starting six controls later](../tt1283_fast_repairs/README.md) gave 12 legal and three robust. Eight of the nine early solutions also had a later solution. The perturbations were drawn from identical seeds in the coordinates of each takeover.

There is a tradeoff between action time and more recent observation. Starting earlier also changes the camera estimate, arm state, drive used to initialize the search and timing of the perturbations. All 20 unchanged attempts reproduced the original fault. Committing to the onset drive without subsequent optical updates solved none. This experiment does not establish a hard physical limit. It argues against spending more budget on the same local search with a changed starting time.

[Plan](protocol.json) · [Results](summary.json) · [Source](../../scripts/experimental/tt1284_onset_practice.py)
