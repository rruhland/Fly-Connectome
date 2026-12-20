# CL643 · Paired departures predicted some preferences but added no value over binary credit

[Protocol](PROTOCOL.md) · [Readout](../../scripts/continual/consequence_direction.py) · [Verification](../../scripts/continual/consequence_direction_score.py) · [Results](results.json) · [Tests](../../tests/test_paired_vision.py)

Independent optic_critic suggested learning from the continuous contrast on equal-award pairs and warned against branch selection. Because [CL642](../cl642_paired_vision/README.md) gave unreliable absolute clearance, use only the measured outgoing velocity difference within each pair. Fit the association between that difference and winning, omitting every shot of the scored launch. The association got the sign right on 13 of 18 changed outcomes. Mean squared error across all 54 readable pairs was .280 vs .333 for zero. Equal-award pairs contributed 47% of the absolute credit.

Use those signed scores to combine differences of achieved arm effects into one change in the [CL640](../cl640_follow_motion/README.md) request. The resulting arm is still driven by the current encoder history. Ordinary binary credit uses just the 18 different-award pairs. No held outcomes enter the policies. Rolling uses an additional optical revision.

| Controller | Legal of 93 | Stable | Saves | Lost | Stable saves |
|---|---:|---:|---:|---:|---:|
| CL640 | 60 | 52 | 0 | 0 | 0 |
| Optical | 61 | 57 | 3 | 2 | 3 |
| Negative | 58 | 39 | 4 | 6 | 1 |
| Shuffled | 61 | 55 | 3 | 2 | 1 |
| Binary | 62 | 58 | 3 | 1 | 2 |
| Rolling | 69 | 64 | 10 | 1 | 9 |

Three robust saves fell below the registered four. Binary credit did better on both outcomes. Stop before fitting a contextual gate. Preserve the paired archive for other mechanisms. Verified all 24,667 nominal control cycles and matched the two unchanged controllers and both shifts to CL640. Run `python -m scripts.continual.native_batch consequence_direction 0 1 2 3` then `python -m scripts.continual.consequence_direction_score`. Primary design and implementation, 77.45 CPU seconds.
