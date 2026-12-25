# CL1070 · The arm match survived equalizing the size of the movements

[Protocol](PROTOCOL.md) · [Study](../../scripts/continual/matched_excitation.py) · [Results](results.json) · [Tests](../../tests/test_matched_excitation.py)

The [CL1058](../cl1058_desk_crossover/README.md) bounce commands had larger increments than the table commands. Match the sum of squared increments separately in every source pair on each of three axes. Preserve the smaller budget and use dynamic programming over position and remaining squared counts to find the closest integer changes to the scaled motion. Enforce the same 8-count write and 34-count position bounds. Use only commanded movements for the match. With the original pairing, the two groups now have identical RMS changes of .180°, .172° and .258°. Each exposure has 16 active slots and eight holds. The original CL1058 summary reproduced before changing sources.

## Mean absolute displacement prediction error in degrees per exchange

| Prior | First six | First reversal | First six holds |
|---|---:|---:|---:|
| Bounce on matching actuator order | .02527 | .03250 | .03321 |
| Bounce on opposite order | .03803 | .04284 | .04887 |
| Table on matching order | .02651 | .03065 | .03544 |
| Table on opposite order | .03978 | .04134 | .04443 |
| Bounce on matching order, frozen | .02398 | .03336 | .03558 |
| Reset | .04171 | .03438 | .04209 |

Across all eight cyclic pairings, the matching bounce prior predicted early motion better than opposite-order table on all 11 target launches, averaging the two orders and eight single-exposure fits. The gain ranged from .01399° to .01491°. Matching bounce also beat opposite-order bounce on every launch. Relative to matching table the average advantage was only .00072° to .00164°, down from .00359° before matching in CL1058. Both order-specific averages stayed positive as did the estimate after removing the strongest launch. Matching table was better at reversals in the primary pairing. Freezing matching bounce beat continued updates on every launch for the first six steps. Updates helped on average during the holds.

The actuator order swaps shoulder and elbow dynamics. Command shape, reversal counts and frequency of movement still differ. The matched movements are synthetic, and all eight pairings reuse the same targets. This isolates a body-dependent effect on prediction in a simulated desk model. It cannot demonstrate task performance, real-arm accuracy or successful retention after learning to bounce.

Run `python -m scripts.continual.matched_excitation`. Python and Node CPU 11.47 seconds.
