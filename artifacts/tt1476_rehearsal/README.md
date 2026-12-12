# Earlier experience helped most at the beginning of practice

Within six attempts, nearby earlier successful motions solved **17 of 48** fast side faults. Varying the original missed motion solved eight and using unrelated successes solved three. On matched faults the local library solved 13 that varying the original missed, while the reverse occurred four times. With more attempts, varying the original motion caught up. The proposed feedback update fell one solution behind keeping the local distribution fixed. Stop this update.

| Historical practice | 6 attempts | 12 | 18 | 24 | Stable at 24 on independent checks |
|---|---:|---:|---:|---:|---:|
| Nearby successes with feedback | 17 | 22 | 24 | 26 | 9 |
| Same nearby starts, fixed distribution | 17 | 20 | 21 | 27 | 10 |
| Unrelated successes with feedback | 3 | 7 | 11 | 15 | 7 |
| Smooth changes to own missed movement | 8 | 16 | 20 | 25 | 13 |

The [training teacher](../../scripts/experimental/tt1476_rehearsal.py) resets the same historical approach and tries batches of six joint target histories. The local mean and directions of variation come from the twelve nearest earlier successes. An alternative uses twelve unrelated successes. The final control starts from the arm's historical references on the missed attempt with generic smooth perturbations. This is a comparison of proposal strategies. The local and fixed rows share their first batch exactly. All except fixed shift the next batch toward the best two previous attempts, using measured departure relative to a target and distance from the paddle center. Stop after the first batch with a legal shot. Only the teacher sees physical measurements or alternate outcomes.

Eleven of 26 local solutions retained at least five of six initial rate perturbations, below the required 16. The [independent comparison](../tt1478_motion_stability/README.md) used the same new perturbations across all strategies. These attempts reused 48 distinct physical approaches, many from the same launch IDs. They give evidence about training cost and fragility. No player could choose a successful action in advance from these results.

[Plan](protocol.json) · [Results](summary.json) · [Cases and checks](../../tests/test_tt1473_unified_wings.py)
