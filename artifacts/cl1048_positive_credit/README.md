# CL1048 · Correcting the issued direction still lost a pair

[Protocol](PROTOCOL.md) · [Readout](../../scripts/continual/positive_credit.cjs) · [Session](../../scripts/continual/positive_credit.py) · [Verification](../../scripts/continual/positive_credit_score.py) · [Results](results.json)

**Reject the change.** When a local lesson predicts less speed underway than the original mean, assign that shortfall along the present speed sensitivity of each joint, normalized by total impulse energy. Every one of 151 altered writes increased the predicted contribution to lift at that instant under the learned model, checked against the nominal write on the identical prefix. The 198 changed writes under the rotated model also passed. These are local model effects. Future feedback and the real movement can change the result.

| CL1029 later 44 offers | Pairs | Through fourth | Active hits / in band | Low flexible pairs | Preparation flags |
|---|---:|---:|---:|---:|---:|
| Local | 27 | 20 | 105 / 34 | 4 | 5 |
| Rotated | 28 | 19 | 104 / 32 | 5 | 4 |
| Original | 28 | 20 | 108 / 33 | 5 | 4 |

All first releases matched. Local kept 102928 and 102930 but still lost 102937 compared with original, gaining no new pair. Eight misses per controller, no early writes or held activations. Measured rapid turns/s increased from 2.81 to 2.92, total turns from 15.79 to 15.85 and jerk/speed fell from 713 to 681 over 52.37 matched seconds. Peak blade path after preparation rose from 2.54 to 3.20 mm. Median longest run stayed at two. No transfer of the correction to hardware or table play.

Run `python -m scripts.continual.native_batch positive_credit 0 1 2 3` then `python -m scripts.continual.positive_credit_score`. 490.15 Python CPU seconds excluding Node and an initial checker type error.
