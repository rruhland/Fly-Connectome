# CL262 · Learning to adjust to an unknown table from earlier arrivals

[Protocol](PROTOCOL.md) · [Memory](../../scripts/continual/surface_memory.py) · [Live trials](../../scripts/continual/surface_session.py) · [Interventions](../../scripts/continual/surface_controls.py) · [Scorer](../../scripts/continual/surface_score.py) · [Results](results.json)

An independent review found that all 85 muted rebounds in CL259 were slower toward the arm. The vertical correction omitted that change. The CL260 public estimates projected a median 23 ms extra travel time. At a slower incoming speed the ball falls longer after rebounding. Fit the change in vertical rebound and fractional speed loss together. Use regularized linear least squares on four optical errors at the CL223 receive plane. Store a two by two information matrix and a two-element vector. Retrieve an adjusted direct joint movement and apply CL261's coordinated drive when both signs clear one estimated standard deviation. This rule was designed in advance. Only the optical prediction errors update the full memory.

Start with the practiced CL242 player and empty surface memory in each of two groups. Each shot starts with a reissued regular opening until the first earned incoming cue. Change table damping to 65 for that arrival only. Execute the online movement in the full game, obtaining new observations from both rendered external cameras. Update after the choice using a later pre-contact measurement, including on failures. No identity of the table, numerical calibration, future ball state or planning teacher reaches the controller. This is a changed-physics arrival test, ineligible for the full-streak goal.

| Rule | Legal A / 15 | Legal B / 13 | Stable total | First five A / B | Legal after first four A / B |
|---|---:|---:|---:|---:|---:|
| Online | 8 | 6 | 7 | 3 / 1 | 6 / 5 |
| Original or reset | 1 | 3 | 0 | 0 / 0 | 1 / 3 |
| Always stronger drive | 6 | 3 | 2 | 3 / 0 | 4 / 3 |
| Learn forecast only | 2 | 2 | 1 | 1 / 1 | 1 / 1 |
| Learn and change rate only | 9 | 5 | 7 | 4 / 1 | 6 / 4 |
| Last measurement | 5 | 3 | 6 | 3 / 2 | 3 / 2 |
| Average residual | 7 | 5 | 6 | 3 / 0 | 5 / 5 |
| Fixed informed adjustment | 8 | 4 | 5 | 3 / 1 | 6 / 4 |
| Retain win measurements | 5 | 5 | 5 | 2 / 0 | 4 / 5 |
| Retain failure measurements | 8 | 6 | 8 | 3 / 1 | 6 / 5 |
| Vertical only | 4 | 3 | 2 | 1 / 0 | 4 / 3 |
| Full with vertical choice held | 9 | 6 | 7 | 3 / 1 | 7 / 5 |

The 28 distinct launches are historical. The first four of each group appeared in CL260. All 28 supplied a measurement and matched independently replayed contacts and awards. The first shot failed in each group. The drive became active after one observation on A and two on B. Compared to clearing memory each launch, the learner rescued ten and displaced none. Versus always-drive it rescued six and displaced one. Holding the movement index selected by the vertical estimate, longitudinal compensation made 15 vs seven. A smaller median absolute timing error accompanied the free online rule, 6.44 vs 21.58 ms on A and 5.87 vs 17.48 on B.

**The primary screen passed.** The rate-only comparison tied the combined movement, and failure measurements alone tied full. The intervention arms use the actual player's prior measurements and outcome masks, with no branch feedback. The full rule is self-supervised. Neither benefit from both outcome types nor retention follows. See [CL263](../cl263_surface_repeat/README.md) for the disjoint test.

In the CL161 environment run python -m scripts.continual.surface_session for 0 and 1 separately, then python -m scripts.continual.surface_controls for each, then python -m scripts.continual.surface_score. Completed sessions and 518 matched branches used 128.71 CPU seconds.
