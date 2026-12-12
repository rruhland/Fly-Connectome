# Direct control with an additive change

[Enrollment](protocol.json) · [Timing and scores](edit.json) · [First differences](summary.json) · [Code](../../scripts/experimental/tt958_live_edits.py) · [Control](../tt957_mixed_practice/README.md)

Use the single edit that earned the most practice wins across the 43 TT956 approaches. All 24 TT957 assignments and starting memories are identical. Apply it at the public right cue during recovery and active control, retaining the full live controller and its updates. The first difference in each of nine games occurred 6–8 ticks before the usual onset. Three converted failures to legal returns and one spoiled a win. Both opening failures remained.

The median stayed at **3**. Game 17 improved from 5 to 19, but games 3 and 19 fell from 16 to 7 and from 20 to 10. Both first changed strokes in those two shorter games were legal. The total fell from 100 to 96 with 95 physical replies. Stop this edit. Track later consequences in addition to first-shot outcomes.

Run `python -m scripts.experimental.tt958_live_edits run` and `report`. Saved active movements and their memory transitions are reconstructed from public observations. The [tests](../../tests/test_tt957_mixed_practice.py) also check each first edited recovery command. Live run and checks took 154 CPU seconds. These assignments have already been used in development.
