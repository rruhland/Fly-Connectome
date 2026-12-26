# CL1603 · Better prediction coexists with poor movement choices

[Protocol](PROTOCOL.md) · [Interventions](../../scripts/continual/revisit_credit.py) · [Results](results.json.gz) · [Tests](../../tests/test_revisit_credit.py) · [Additional timing and expiry audit](../../scripts/continual/revisit_window.py) · [Audit results](window.json)

**Only two release seeds could benefit from any of these alternatives.** The most useful stored model sometimes belonged to the wrong arm. This limits what better retrieval can achieve through the existing three response numbers.

## Predict the same observed trajectory

Replay the public commands and encoders produced by the addressed observer in [CL1602](../cl1602_response_revisit/README.md) for all six attempts. Compare absolute errors in degrees on the last two, 28 active of 32 offers. The first six increments end at 200 ms. The active window excludes the increment into the first hold. All includes subsequent hold observations available before the end of the recording.

| Estimate | First five | First six | First nine | 648 active intervals | All |
|---|---:|---:|---:|---:|---:|
| Addressed | .06657 | .06750 | .07008 | .05463 | .02653 |
| Pooled | .06771 | .06694 | .09045 | .06229 | .02998 |
| Local | .10329 | .10107 | .10315 | .07173 | .03391 |
| Delete first visit | .09400 | .09287 | .09729 | .06742 | .03208 |

Addressed memory is useful for predicting this repeated arm. By the time it clearly improves on pooling, the earlier control decisions that matter have already occurred. The wrist alone had lower active error using pooled (.03385° vs .03898°). Independent review motivated the active-window comparison and a check on the earlier CL1601 transitions into forced holds.

## Reissue after a memory change

Begin each final-visit attempt from the addressed history, even the second attempt of that visit. Hold activation, later camera cues, preparation and nonpitch control fixed. Compute encoder feedback on each trajectory. Each stored response is learned on one preceding activation. The first and middle means use equal weight within a visit. Early uses the first mean for six decisions then resumes attention, late does the reverse. Scoring the best alternative per launch requires the outcome and is diagnostic only.

| Response | Powered | Different command histories |
|---|---:|---:|
| Addressed | 23 | 0 |
| Local | 23 | 28 |
| Delete first visit for this attempt | 24 | 27 |
| First mean | 24 | 23 |
| Middle mean | 24 | 28 |
| Early | 24 | 23 |
| Late | 23 | 1 |
| Latest only | 24 | 27 |

Perfect selection including every individual stored response could reach 26. On 155515 constant both arm orders needed the exchanged response. With the original arm restored the remembered **other** arm gave 45.84 mm vs 41.24 mm. With the exchanged arm restored, remembering it gave 47.82 vs 39.74 mm. The first altered issue occurred at 33 ms in both. A mean from either visit alone saved just one. The third possible gain was on 155506 combined with the exchanged arm restored. Deleting the first visit changed the fourth command and moved the third rise from 44.51 to 45.14 mm. The difference from CL1602's 45.51 mm after deletion follows from keeping the previous attempt's history fixed. The score boundary is 45 mm.

Run `python -m scripts.continual.revisit_credit` followed by `python -m scripts.continual.revisit_window` with outputs absent. The paired study took 10.19 CPU seconds. [CL1604](../cl1604_body_order/README.md) changes the actual first body to disentangle history and spin.
