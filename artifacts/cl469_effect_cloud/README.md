# CL469 · A coordinated correction can reach additional successes

[Plan](PROTOCOL.md) · [Training teacher](../../scripts/continual/effect_cloud.py) · [Checks](../../scripts/continual/effect_cloud_score.py) · [Breakdown](results.json)

For each [CL468](../cl468_late_axis/README.md) decision, use privileged physical responses to probing each joint and a reference set of stable contacts from other launches to solve for a coordinated movement change. This teacher needs counterfactual outcomes. It cannot choose actions during deployment.

| Intervention | A legal / stable | B legal / stable |
|---|---|---|
| Unchanged | 53 / 49 | 60 / 56 |
| Velocity and radial offset | 59 / 51 | 66 / 60 |
| Velocity | 58 / 52 | 61 / 53 |
| Radial offset | 55 / 49 | 65 / 60 |
| Permuted joints | 52 / 43 | 55 / 46 |

The combined teacher saved eight and displaced two in A. It saved seven and displaced one in B. Six and three rescues were stable, including two and one the single-axis library could never rescue stably. All three had originally contacted within 76 mm of center. This cutoff is an approximate grouping by radius. It does not classify the physical contact surface. Both components contributed unevenly. A privileged intervention clearing this gate warrants a public-input learning test. No additional evidence for live or continual learning.

From CL468 run `python -m scripts.continual.native_batch effect_cloud 0 1 2 3` and `python -m scripts.continual.effect_cloud_score`. Primary, 1,965 branches, 88.76 worker CPU seconds.
