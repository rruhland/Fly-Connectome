# CL412 · Whole movements from successful demonstrations left little room for recovery

[Protocol](PROTOCOL.md) · [Movement basis](../../scripts/continual/motion_span.py) · [Native trials](../../scripts/continual/motion_span_trials.py) · [Scoring](../../scripts/continual/motion_span_score.py) · [Results](results.json) · [Tests](../../tests/test_motion_span.py)

From 70 demonstrations on different launches, 50 median movements returned the ball legally. Resample their integrated commands to .44 seconds to arrival. Remove the linear dependence on the public forecast and requested sign. Use one standard deviation in each direction on six principal axes of the remaining 46 × 5 rates. Test around the 70-example affine readout. Control by permuting time before realignment and clipping. The control matches energy before warping. Its executed movements tend to be smaller. [DFKI movement_primitives](https://github.com/dfki-ric/movement_primitives/blob/main/movement_primitives/promp.py#L258-L304) samples correlated basis weights. This test uses empirical directions on the rate histories themselves.

| 81 native CL387 opportunities | Contacts | Legal | Also legal at ±1 mm | New legal / displaced | Stable rescues of a miss |
|---|---:|---:|---:|---:|---:|
| Original | 69 | 55 | 50 | 0 / 0 | 0 |
| Retrieve only successes | 67 | 57 | 48 | 4 / 2 | 0 |
| Any of twelve structured changes | 70 | 63 | 56 | 8 / 0 | 2 |
| Any of twelve disordered changes | 69 | 61 | 55 | 6 / 0 | 2 |

The last two rows use hindsight independently for each metric. No policy earned those counts. One stable rescue per half under both orderings, zero with a change of at least .1 rad in a measured joint by tick 18. Earliest contact 20.375. Median largest absolute joint displacement versus original over ticks 1–18 was .0265 rad across ordered alternatives and .0117 across disordered. A larger repertoire of commands did little for reliable outcomes. **Stop before fitting a selector** as specified. These are development states with privileged native resets. No deployment, online learning or streak result.

Under CL161 settings run `python -m scripts.continual.native_batch motion_span_trials 0 1 2 3` then `python -m scripts.continual.motion_span_score`. 4,884 native branches including shifts, 122.12 worker CPU seconds, 51.91 elapsed. Audit reconstructs commands from the original public inputs and checks the encoder windows and source hashes. Native endings use the CL387 cut evaluator.
