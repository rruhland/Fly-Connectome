# CL769 · Less time against the joint limit did not preserve more early pairs

[Protocol](PROTOCOL.md) · [Policy](../../scripts/continual/reference_motion.cjs) · [Simulation](../../scripts/continual/reference_motion.py) · [Score](../../scripts/continual/reference_motion_score.py) · [Results](results.json)

**Stop both interventions.** The finite reference distribution halved the number of reads ending against the upward limit. It gained one run through fourth and displaced one. The simpler contraction gained two and displaced one. Both lost one pair on the flexible tool. The contraction's through-fourth gain disappeared on removal of its best seed. Neither method earned a larger test.

| Controller, 16 starts each | Second | Pair rigid / flex | Through fourth | Active / in band | Zero active | Open | Terminal near Ready |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL761 gradual | 14 | 7 / 6 | 7 | 37 / 0 | 2 | 1 | 5 |
| Finite reference | 14 | 7 / 5 | 7 | 35 / 0 | 2 | 1 | 5 |
| Contraction | 14 | 7 / 5 | 8 | 41 / 2 | 2 | 3 | 3 |

| Median motion except counts | Reads at upward / downward limit | Full steps | Reversals / moving s | Issued / actual jerk per speed s⁻² | Post-expiry path ° |
|---|---:|---:|---:|---:|---:|
| Gradual | 138 / 10 of 523 | 429 | 16.1 | 1245 / 648 | 1.52 |
| Finite | 67 / 4 of 506 | 419 | 17.3 | 1264 / 650 | 1.74 |
| Contraction | 36 / 1 of 537 | 425 | 17.6 | 1328 / 631 | 1.31 |

All starts activated with no premature writes. Median authorization, first reference change and first actual movement were 183, 233 and 317 ms for all three. First measured movement differences relative to gradual preceded the third contact on every trial by a median 301 ms for finite and 523 ms for contraction. Upward and downward limits count reads with a live request and any pitch reference at −34 or +34 counts, respectively. Full steps count any joint change of eight counts. Open flights and unequal expiry times limit comparisons of recovery.

## The intervention

For each starting count precompute the expected increments and their covariance under equal probability for every permitted neighboring count including a hold. At a boundary the expected first increment points back into the feasible range. Center the second moments and divide by the variance of one interior increment so the original regression regularization remains comparable. For the simpler baseline use a contracting reference with factor 1 − 8/34. Only the present increment is produced. The current encoder regression and the four [table-tool responses](../cl758_table_tool/README.md) map the statistics to the angle and speed readout. No sampled or planned action sequence.

Eight fresh releases on two blades, with changed actuator response order, recurrent settling, rolled and slower dimmer imaging and .70 restitution starting at the second contact. No motion training across attempts. An exact two-second run on each. No waiting-only or physical evaluation. Use the CL759 environment. About 154.85 Python CPU seconds for generation and 5.73 for verification, excluding Node.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.reference_motion "$k"
done
python -m scripts.continual.reference_motion_score
python -m pytest -q tests/test_reference_motion.py
```
