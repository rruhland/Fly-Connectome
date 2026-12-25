# CL1078 · Conditioning on the previous command smoothed movement and lost two hits

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/correlated_writes.cjs) · [Sessions](../../scripts/continual/correlated_writes.py) · [Scoring](../../scripts/continual/correlated_writes_score.py) · [Results](results.json) · [Tests](../../tests/test_correlated_writes.py)

The [CL1072](../cl1072_unbroken_response/README.md) motor treats successive rate commands as independent. Instead assume a correlation of .65 between consecutive increments on each pitch joint. Given the most recent increment, calculate the expected contribution of persistent movement to orientation and lift. Accumulate how much the present increment can change each outcome under this correlation and condition on the desired pitch and speed. Send one bounded write. No future observation or action search. The model parameter is fixed. The response from hand to paddle is estimated during the 3.67 s empty startup. All versions continue learning joint response and visual corrections.

| Paddle estimate and increment model | Pairs / 32 | Through fourth | Hits | Hits on later 28 | Slow paddle hits | Flags |
|---|---:|---:|---:|---:|---:|---:|
| Own, correlated | 7 | 3 | 41 | 28 | 4 | 1 |
| Own, independent | 7 | 4 | 38 | 26 | 5 | 1 |
| Displaced, correlated | 7 | 3 | 38 | 27 | 5 | 2 |
| Table filters, correlated | 7 | 3 | 37 | 27 | 6 | 2 |
| Table filters, independent (CL1072) | 7 | 2 | 43 | 31 | 9 | 1 |

Every method recovered the same seven pairs after passive first contact and missed the same eight starts. None achieved a pair on the slow or mixed apparatus. Only four of eight slow-paddle drops reached an active second strike with local correlation, compared with seven in CL1072. No early writes or held activations. Ongoing runs can be censored at two seconds.

Matched later motion improved against CL1072. Measured rapid turns fell from 3.32/s to 2.57/s, measured jerk divided by speed from 682 to 638 and issued jerk divided by speed from 1341 to 1182 per second squared. Isolating correlation with the same local calibration reduced rapid turns from 3.00/s to 2.58/s and measured jerk per speed from 674 to 636. The windows are matched separately in each comparison. Keep the movement finding. Reject promotion on play.

The recursive covariance calculation matched explicit Gaussian conditioning, and zero correlation matched the earlier independent readout. Verified startup estimates, reconstructed response updates with a dense solve and replayed actions, optics and drive histories. CL1072 supplies the unchanged comparison. Run `python -m scripts.continual.native_batch correlated_writes 0 1 2 3` then `python -m scripts.continual.correlated_writes_score` in a scratch checkout. Python CPU 661.65 s generation and 164.60 s replay, excluding Node.
