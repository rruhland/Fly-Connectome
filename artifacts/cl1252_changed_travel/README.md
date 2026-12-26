# CL1252 · The more accurate model earned fewer pairs

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/changed_travel.py) · [Tests](../../tests/test_arm_cycle.py) · [Results](results.json)

Hold each [CL1249](../cl1249_arm_cycle/README.md) command history fixed and compare all four fits on the same movements. At active readouts update through the current encoder sample and predict how far the next three executed commands moved the arm. Reconstructed weights matched the corresponding player. These are conditional forecasts using the actual upcoming commands. No future encoders enter the prediction. Average within each offer first. There were 3,969 overlapping windows from 124 eligible offers including repeats across four command sources. Four had no usable readouts. The same four rooms and drops recur.

Mean absolute error in degrees per pitch joint / mm of vertical travel inferred using the Ready tangent.

| Response phase | Offers | Frozen after setup | Single | Fresh | Recall |
|---|---:|---:|---:|---:|---:|
| Original | 44 | .160 / 1.91 | .118 / 1.48 | .136 / 1.64 | .118 / 1.48 |
| Changed | 48 | .455 / 3.00 | .280 / 1.76 | .143 / 1.58 | .120 / 1.42 |
| Restored | 32 | .162 / 1.94 | .190 / 1.52 | .110 / 1.33 | .096 / 1.24 |
| All | 124 | .274 / 2.34 | .200 / 1.60 | .132 / 1.54 | .113 / 1.40 |

Recall reduced joint error by 43% vs single. Estimated lift improved by just .20 mm. Gains remained on all four command sources and averaged .14 mm across rooms excluding the best room. The gain shrank during projection onto vertical travel. The actual recall player gave up three pairs vs single. A more accurate average travel estimate alone is a poor criterion for changing actions. Check timing, lateral drift and travel at contact before extending the identifier. Paddle flex and actual height are not measured here.

As a follow-up check on the simulated changes, reconstruct each ten-interval hold with the preceding response kept constant and the same requests and disturbance. For single, summed five-joint travel averaged .75° vs .53° on changes and 1.20° vs 1.05° on restorations. The simulator includes residual motion even without switching. It does not establish a physical movement bound.

Run `python -m scripts.continual.changed_travel`. Python CPU 3.76 s.
