# CL368 · Full games confirm an acquired movement gain but no online advantage

[Plan](PROTOCOL.md) · [Player](../../scripts/continual/live_inverse.py) · [Verification](../../scripts/continual/live_inverse_score.py) · [Scores and paired differences](results.json) · [Tests](../../tests/test_live_inverse.py)

Fit the public CL367 kernel to 62 point correction demonstrations on 32 other launches. Store only public request features and teacher action coefficients. During play the motor updates the commanded joints each tick from the current reference, a nominal servo reference and two learned joint offsets with a fixed interpolation schedule. This is imitation with designed timing and a previously trained nominal motor. Only optical surface estimates update online. The lesson producing each correction still used costly privileged training experiments.

Each row uses the same 24 CL349 development cards and native reactive opponent. The first four rows are new. Each command was reissued from public inputs and each game replayed independently in native physics. A missed opponent shot preserves the streak across a replacement serve. Only a subsequent legal arm return earns a point and only arm failure ends the game.

| Policy | Legal | Median | Best | Immediate failures | Opponent replies |
|---|---:|---:|---:|---:|---:|
| Original frozen | 31 | 1 | 7 | 10 | 31/31 |
| Average correction | 45 | 1.5 | 5 | 4 | 45/45 |
| Imitation, frozen | 46 | 2 | 5 | 4 | 45/46 |
| Imitation, online surface | 46 | 2 | 6 | 5 | 46/46 |
| Prior CL349 center, frozen | 51 | 1.5 | 7 | 6 | 51/51 |
| Prior CL349 center, online | 55 | 2 | 12 | 6 | 55/55 |

Frozen imitation saved six openings and displaced none versus original, with 12 games longer and four shorter. The advantage over the mean was one return, split −5 then +6 in the two halves. Seven games lengthened, six shortened. Removing the largest paired gain reverses this comparison. The new family passes the narrow imitation pilot. Most of the benefit came from the shared offset. Keep the prior center motor as a control.

The online player made 70 surface writes. It regained one opening but lost two versus frozen imitation and lengthened six games while shortening eleven. The two halves each tied in total. Stop the surface update here. The online opponent made 37 multi-axis transitions in 46 replies and 20 followed a previous multi-axis change. Spin changes were counted separately. No independent qualification or population reply rate follows.

During four concurrent workers, online policy p99 was 2.52 ms and maximum 12.82 ms. Including simulated camera acquisition and processing, p99 was 58.17 ms and 1,329 of 7,350 cycles exceeded 16.67 ms. The simulator waits for commands, so the score cannot establish real-time performance. No hardware used.

Reproduce under CL161 settings. Run `python -m scripts.continual.live_inverse bank`, then `python -m scripts.continual.native_batch live_inverse 0 1 2 3`, repeat with slots 4–7, then `python -m scripts.continual.live_inverse_score`. 1,213.26 CPU seconds for play and replay. Batches took 219.43 and 135.72 seconds elapsed.
