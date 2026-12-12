# Can the two proposed opening families support local practice?

**Neither family passed.** Keep the physical evidence and skip the proposed extended course on these fixtures. The earlier TT600 proposal concerned local chronological learning. This tests the supply of recurring, difficult openings only. It does not test a learning algorithm.

| Opening | Original TT553 | Four varied full points, legal arm counts | Distinct local flights | Opening faults on variants |
|---|---:|---|---:|---:|
| 12369 compact | 0 | 9, 0, 0, 0 | 1/4 | 3/4 |
| 14639 lateral | 0 | 1, 8, 0, 1 | 3/4 | 1/4 |

We varied only the opponent's requested first stroke, with at most 27 mm lateral offset and small continuous changes in speed, depth and height. The measured serve, seed, native TT478 solver and subsequent request law stayed fixed. The literal TT553 arm played from ready with live cameras until the actual point ending. Both unmodified games reproduced all archived actions, native events and placements exactly. All ten points ended with arm faults, and TT478 physically answered 19/19 legal arm returns. These selected training starts do not count as qualification or as independent opponent testing. Court cost was 37.9 CPU seconds excluding startup.

TT601's existing locality criterion requires a bounce change of at most 12 cm and velocity change of at most 1.25 m/s, excluding cases where the changes were both below 5 mm and 0.10 m/s. On 12369 two of the altered flights bounced over 19 cm from the original despite small request changes. Requested width alone cannot define a practice class. The gate required at least three material local flights and two opening faults on the four variations of each original.

[Protocol](protocol.json) · [Results](summary.json) · [Native point runner](../../scripts/experimental/tt684_local_openings.py)

```bash
m=scripts.experimental.tt684_local_openings
for i in 0 1 2 3; do python -m "$m" "$i" & done
wait
python -m "$m" report
```
