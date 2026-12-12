# A shared movement adjustment for oblique shots

**On the 146 altered shots from four omitted teacher games, the learned change increased estimated good setups from 4 to 55, with 138 legal vs 136 originally.** This reached 37.7% good setups, below the 40% required. Stop the fixed adjustment here.

| Known source drive | Legal | Good setup | Mean absolute width on legal shots |
|---|---:|---:|---:|
| Unchanged | 136 | 4 | 49.2 cm |
| Add learned change | 138 | 55 | 33.7 cm |
| Reverse its sign | 131 | 2 | 64.4 cm |

All widths are modeled at the postbounce approach to TT38's opponent target. These are the same synthetic rotations of incoming velocity as TT675, with the actual successful teacher drive for the original sight supplied. This does not establish generalization to the pupil's postures or a new native result.

On 182 modified sights from the other four teacher games, try both signs of a drive change on each joint across two intervals of the stroke. The first covers ticks 0–2 after +10 and the second 3–5. Measure the change in width, depth and height from each opposing pair. Estimate a common change per unit of incoming sideways velocity by regularized least squares, favoring zero width while keeping depth and height stable. Where either side of a pair fails, penalize the use of the corresponding control. The response depends most on base and wrist rotation. Grading took 68.9 CPU seconds in training and 11.0 in evaluation.

[Protocol](protocol.json) · [Learned parameters](response.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt676_slant_response.py)

```bash
m=scripts.experimental.tt676_slant_response
for i in 0 1 2 3; do python -m "$m" train "$i" & done
wait
python -m "$m" fit
for i in 0 1 2 3; do python -m "$m" hold "$i" & done
wait
python -m "$m" report
```
