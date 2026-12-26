# CL1354 · Learn when to write a new response profile

[Protocol](PROTOCOL.md) · [Memory](../../scripts/continual/infer_body.py) · [Replay](../../scripts/continual/infer_body_score.py) · [Results](results.json)

The learner independently separated table movements from both kinds of bounce movement in all four [CL1352 histories](../cl1352_servo_switch/README.md). **All simulated and recorded bounce trajectories updated the same second profile.** This retained table predictions, but left some of the benefit of separate hardware experience unrealized. See [order test](../cl1355_response_group/README.md).

### Method

Use the [joint-state learner](../cl1314_servo_profile/README.md) as the underlying predictor. At each new movement reset transient state and make working copies of the protected profiles. Update these, a fresh table-based learner and one pooled learner every step. Use the CL1352 weighting rule on errors seen in this movement. Afterward, update only the profile whose predictions had the lowest cumulative clipped error. A winning fresh learner gets a separate slot if space remains. At most four profiles plus the live pool. Model identity, block changes and cadence are hidden. Only the assisted comparator gets the identity.

### Prediction

Next-interval mean absolute error in degrees. The fixed earlier motor commands remain unchanged. Starting from table training each movement is Reset. Uniform retains the same write rule and disables adaptive read weighting. The stronger underlying model matters, so compare within each row.

| Block | Adaptive | Uniform | Reset | Pool | Known identity |
|---|---:|---:|---:|---:|---:|
| Table | .05167 | .05537 | .07099 | .05151 | .05151 |
| Simulated bounce | .03295 | .03957 | .04093 | .04107 | .03060 |
| Physical recording | .08593 | .09613 | .11496 | .08667 | .07817 |
| Table return | .03992 | .05665 | .07682 | .05638 | .03689 |
| Simulated return | .02556 | .03531 | .04006 | .03755 | .02097 |
| Recorded return | .07609 | .08586 | .10281 | .07739 | .06946 |

- The first physical recording averaged .10166 vs .10241 reset and .11212 pooled. The first recording on return averaged .08754 vs .10356 reset and .10837 pooled. Across later recordings the pooled gap narrowed. The first five transitions per recording on return favored pooling (.08100 vs .08783).
- On return, average errors improved 29% on table, 32% on simulated bounce and 1.7% on recordings against pooling. One of four histories lost on recorded return. All four use **the same 18 Desk 65 recordings**, with different simulated exposure.
- Check residual motion when commands stop changing. Use the first three repeated commands after a change and measure error on each following encoder increment. For 63 transitions on physical attempts 41–50, .08449 vs .08366 pooled. For 44 transitions on 51–58, .06599 vs .06835 pooled and .09049 reset. A better forecast alone does not damp a real arm. No closed-loop control change, no hardware test or new game score.

Run `python -m scripts.continual.infer_body_score` with the public real-bouncing commit present. CPU 21.60 s.
