# How unusual is the time available when a stroke begins?

On TT994 prior, **12 of 24 faults** had unusual projected position despite familiar timing across the two camera observations. One fault showed the reverse. The corresponding counts for TT957 and TT969 combined were 22 and five out of 48. The position and timing alerts overlap, and the number of attempts in each category matters.

| Historical sample | Both familiar | Unusual position only | Unusual timing only | Both unusual |
|---|---:|---:|---:|---:|
| TT905 second half | 12/1,308 | 8/68 | 2/68 | 2/5 |
| TT957 and TT969 | 7/150 | 22/66 | 5/14 | 14/36 |
| TT994 prior | 3/103 | 12/58 | 1/9 | 8/22 |

Cells count **faults / approaches**. Position uses projected lateral location and height at control six after onset. Timing uses the pair of projected times to the receiving plane at onset and six controls later. Familiar timing here means a familiar pair of readings. Neither test measures true impact time.

## What could a controller detect?

[TT503](../../scripts/experimental/tt503_factored_servo.py) uses a distance threshold at y below −0.49 m to initiate the main swing. Recovery can already move the joints before that threshold. At that first swing cue, unusual position flagged 18 of TT994's 24 faults on 67 of 192 approaches. Unusual time flagged eight faults on 31 approaches. The table below compares observations available six controls later.

| Observation at +6 | TT905 second half | TT957 and TT969 | TT994 prior |
|---|---:|---:|---:|
| Time remaining | 5/73 | 21/51 | 9/36 |
| Projected lateral position and height | 10/73 | 36/102 | 20/80 |
| Projected velocity | 8/73 | 26/68 | 12/44 |
| Position and velocity | 11/73 | 43/110 | 22/85 |
| Full TT988 cue | 9/73 | 40/98 | 21/77 |

Each cell counts faults among the flagged approaches. Following [TT988](../tt988_public_support/README.md), take distance to the fifth nearest observation in the first 24 TT905 games in TT976 units. For each feature subset use the 95th percentile of distance in the next 24 TT905 games. The subsets therefore flag equal numbers on standard games. They flag different numbers on mixed games. All TT994 observations came from the prior role alone. Awards never enter distances. Game histories and scores were previously inspected.

The stronger standard policy rarely encountered these projected positions. The wider partner exposed many more of them, and even familiar approaches had some extra faults. Timing can also carry position information through the projection. These associations alone cannot show that suppressing a timing input would help, or that shifting the swing onset would fix a fault. The [release intervention](../tt1045_optical_stopping/README.md) found little headroom for changing only the last visual update.

A distinct next test would adjust preparation **before** +6 while holding the optical finish rule fixed. Pair earlier preparations with the same final joint position and nonzero velocity from demonstrated strokes. Score on identical arrivals, charging for any earlier wins spoiled. [Mülling and colleagues](https://www.ias.informatik.tu-darmstadt.de/uploads/Publications/Muelling_IJRR_2013.pdf) describe striking movements in robot table tennis. [DFKI's reference implementation](https://github.com/dfki-ric/movement_primitives/blob/main/movement_primitives/dmp/_dmp_with_final_velocity.py) provides a movement primitive with a specified final velocity, adjustable duration and a fitted forcing term. No such movement was tested here.

[Source](../../scripts/experimental/tt1046_clock_support.py) · [Counts and input digests](summary.json)

Run `python -m scripts.experimental.tt1046_clock_support`.
