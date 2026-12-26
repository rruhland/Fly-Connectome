# CL1627 · Which release lessons transferred?

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/release_memory.py) · [Results](results.json) · [Tests](../../tests/test_release_memory.py)

**The learned local appearance features improved coverage, but the classifier accepted one more wrong cue than the fixed-color control.** A signed example from the new setup failed to improve any other decision. Reject promotion.

During practice only, update a ridge regressor after each eligible simulated example with +1 for a genuine departure and −1 for continued support or a premature signal. At the first motion-qualified opportunity in the [CL1625 window](../cl1625_release_window/README.md), predict from recent movement in radii, estimated rates, and changes on either side of the ball with their pairwise products. The local features were available on 37 practice examples across seven of eight [CL1624](../cl1624_swept_support/README.md) rooms, 14 positive and 23 negative. Sign above zero accepts. Unavailable evidence abstains. The local color model is learned from each pause, separate from the classifier.

| Development on [CL1626](../cl1626_pause_match/README.md), 88 offers | Eligible | Timely | Late | False |
|---|---:|---:|---:|---:|
| Local | 49 | 15 | 3 | 10 |
| Fixed | 59 | 6 | 2 | 9 |
| Motion alone | 59 | 0 | 0 | 1 |
| Local with rotated practice labels | 49 | 0 | 0 | 6 |

On the same 49 local opportunities the fixed model scored 6 timely, 2 late and 7 false. The local model caught five ordinary, four withdrawing and six nudged drops. It accepted seven 30 mm substitutes, two hidden holds and one near substitute. The protocol mistakenly describes withdrawal as unseen. Withdrawal was practiced. The nudge and 30 mm substitution were new. Both sets of scenes had been examined before this test.

With the [CL1630 timing correction](../cl1630_reacquire_drop/README.md) for an accompanying research cue, the four methods respectively gave timely / late / false counts of 8 / 3 / 6, 4 / 2 / 4, 0 / 0 / 1 and 0 / 0 / 0. No observer was allowed to act.

For the assisted comparison exclude all eight visibly accelerating carries from scoring. Six had a local feature vector to teach with. A negative update on that example or the next room's example changed no other decision. Reversing its label actually added a timely and a late withdrawal. These data do not support relying on a single label at setup.

Run `python -m scripts.continual.release_memory` on the two sets of archived room files with output absent. Recorded CPU 0.52 s.
