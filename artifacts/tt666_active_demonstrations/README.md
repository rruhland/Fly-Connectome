# Acquire full feedback movements on the learner's own approaches

**The training teacher found a legal movement on 143/148 approaches, one below the required 144.** It retained every nominal TT655 success. These are outcomes selected with hindsight in a training model. No policy received these solutions for a native or transfer run.

| Metric | TT655 | Selected training movement |
|---|---:|---:|
| Legal at central estimate | 133 | 143 |
| Legal and estimated placement ≥1 m | 83 | 133 |
| Legal at all three estimates | 122 | 136 |
| Legal and placement ≥1 m at all three | 72 | 123 |
| Legal among 51 fast lateral approaches | 43 | 47 |

The optical readout fits an affine movement to 80 earlier teacher strokes from TT476. Use the observed covariance of the remaining motor errors to propose changes across all ten ticks and five joints. Score the original and eight opposing pairs. Form another 16 movements based on the top four and the prior variation. This yielded a legal option on 142 arrivals in round one and 143 overall. The four finalists and original were also graded under the two TT38 perturbations of the training model's ball estimate. Prefer original on close ties, never replace a legal movement with an illegal one and never decrease the number of successful perturbations. Keep failures in the archive.

Scoring and selection took 116.1 CPU seconds for 6,364 nominal attempts. The compact **43 trials per arrival** treatment is strictly for training. Every baseline reissued TT665 placement to 1e−8. All five unresolved cases were genuine historical TT553 failures. [TT667](../tt667_preparation_authority/README.md) compares control authority on another preparation of those same shots.

[Protocol](protocol.json) · [Results](summary.json) · [Acquisition](../../scripts/experimental/tt666_active_demonstrations.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt666_active_demonstrations "$i" & done
wait
python -m scripts.experimental.tt666_report
```
