# The adjustment did not transfer to the wider partner

[Method](protocol.json) · [Scores](summary.json) · [First changed strokes](comparison.json) · [Code](../../scripts/experimental/tt909_broad_adjustment.py)

The earlier [TT891 screen](../tt891_credit_reach/README.md) warned of two changed opening wins on this historical course. After the standard roster passed, we measured how far generalization fell short using the same twelve TT873 starts, TT861 memory, broader reactive partner and terminal rules. TT888 was the only motor change. All 29 legal returns were answered.

| Motor | Median | Zero | Legal | Left beyond 30 cm | Right beyond 30 cm | High at least 1.25 m |
|---|---:|---:|---:|---:|---:|---:|
| TT873 | 1.5 | 0 | 43 | 5/12 | 1/3 | 0/1 |
| TT909 | 1 | 1 | 29 | 2/8 | 0/2 | 0/1 |

Eight starts had different active commands. On the first such approach the adjusted player saved none and lost one opening. Two other games shortened after a paid stroke. Later commands can change through the accumulated memory as well. On seven terminal approaches the initial optical projection was left of −30 cm. Do not promote this motor alone on broad play.

Run `python -m scripts.experimental.tt909_broad_adjustment run`. This run used worker core 4.
