# CL1355 · Order affects which motor memories survive

[Protocol](PROTOCOL.md) · [Scorer](../../scripts/continual/response_group.py) · [Results](results.json)

Replay the [same histories](../cl1354_infer_body/README.md) while independently changing two factors. Sample the table tape at 60 or 30 Hz. Present simulation or the recorded arm immediately after table, then the other bounce source. Repeat in the same order on return. Desk 65 intervals had a median of 33.39 ms, with 5th and 95th percentiles of 31.59 and 34.81 ms. Only the sampled references at the current and earlier times are available. Thinning table recordings hides intervening commands and lengthens the horizon, so absolute table errors across rates are incomparable.

**With simulation first, every history kept two profiles at both rates.** Table updated one and all bounce movements updated the other. With recordings first at native rates, two histories used three distinct profiles. One combined table and Desk 65. One combined both bounce streams. At 30 Hz with recordings first, two histories again used three profiles. The other two shared bounce knowledge on return, one after shifting from the table profile. All table returns updated their original profile. Matching nominal cadence alone did not separate simulated and physical responses.

Mean absolute next-step joint error in degrees. Each cell gives adaptive vs pooled. The assisted model with identity scored .07699 on first recorded return and .06946 overall on recorded return in every condition.

| Table rate | First bounce source | First recorded return | All recorded return | All simulated return | All table return |
|---|---|---:|---:|---:|---:|
| 60 | Simulation | .08754 / .10837 | .07609 / .07739 | .02556 / .03755 | .03992 / .05638 |
| 30 | Simulation | .08966 / .09955 | .07902 / .07937 | .02586 / .03357 | .12615 / .14800 |
| 60 | Recordings | .08501 / .11049 | .07464 / .07726 | .02424 / .03819 | .04080 / .05613 |
| 30 | Recordings | .08938 / .10307 | .07803 / .07975 | .02477 / .03327 | .12733 / .14796 |

These are repeated measurements on the same records. Overall recorded gains against pooling are small in every condition. For a practical learner investigate retaining a separate fast estimate of mismatch alongside shared knowledge even when a simulated profile beats a cold start. Evaluate on simulation first. No new hardware data or motion.

Run `python -m scripts.continual.response_group`. CPU 55.17 s plus the reused original condition.
