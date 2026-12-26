# CL1260 · Correcting lateral drift in play

[Protocol](PROTOCOL.md) · [Joint correction](../../scripts/continual/edge_play.cjs) · [Verification](../../scripts/continual/edge_play_score.py) · [Results](results.json)

The [CL1259 track](../cl1259_edge_track/README.md) continues across vertical reversals. Predict side displacement 100 ms ahead. At 30 mm or more off center and with two to six control intervals remaining, estimate the unserved part of a small inward tilt. Use learned joint response to favor changes that disturb upward speed less. Adjust the proposed joint write by at most two counts per axis within the existing bounds. Feed the changed write back into the body learner. Independent Python reconstruction checks delivered data, angle estimates, changes and command histories.

Same [CL1253](../cl1253_drop_start/README.md) development rooms, calibrated starts and guidance, no extra practice clips. Each has eight drops then a hold. Ball response changes on drops 3–5, grip and lateral drift on 4–6. The first passive hit earns nothing. A pair requires powered second and third contacts. The last column counts edge endings overall and following a pair, including later exits.

| Method | Second | Pair | Through fourth | Powered hits | Median / best | Edge / after pair |
|---|---:|---:|---:|---:|---:|---:|
| Balanced reference | 26 | 17 | 4 | 49 | 2 / 4 | 20 / 6 |
| Track | 26 | 16 | 4 | 48 | 1.5 / 5 | 18 / 4 |
| Reverse the correction | 26 | 16 | 3 | 47 | 1.5 / 4 | 22 / 8 |
| Freeze joint learning after setup | 25 | 15 | 3 | 44 | 1 / 4 | 18 / 4 |

Track changed 156 writes on 25 offers. Against balanced, it displaced pairs 125332 and 125334 and a through-fourth on 125334. Fewer edge endings can mean a lost pair. Matched rapid turns fell from 3.19 to 2.73/s and jerk per speed rose from 673 to 677/s². Against freezing, two extra hits and zero extra pairs remain outside the best room. One missed start each and no starts on holds. Reverse and frozen each had one sustained preparation warning on 125307. No promotion. Test how much joint motion will actually follow the current command.

Run `python -m scripts.continual.native_batch edge_play 0 1 2 3` and `python -m scripts.continual.edge_play_score`. Python CPU 527.06 s generation and 171.75 s verification excluding Node.
