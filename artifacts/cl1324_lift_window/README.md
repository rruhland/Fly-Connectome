# CL1324 · The window for the next lift

[Protocol](PROTOCOL.md) · [Diagnostic](../../scripts/continual/pair_window.py) · [Results](results.json) · [Tests](../../tests/test_relay_lift.py)

**Replaying the recorded commands largely explained why the real arm went up while the simulated arm went down.** Measured median lift at 200 ms on Desk 65 was 21.82 mm. The same six increments through four simulated responses gave 18.86 mm quiet or 19.30 mm with signed settling. Median absolute errors were 2.75 and 2.87 mm. Replaying simulated commands produced −11.73 and −11.89 mm vs −11.87 observed. The settling template includes attempt 56. This is a matched-input check with nominal clock, fixed tangent and quantized commands. It cannot predict real response to the new player.

## When can a changed movement still work?

Sixteen of the 32 [CL1323](../cl1323_desk_motion/README.md) drops had a powered second impact and a third contact. Count a pair only when both impacts powered a return under all three simulated outcomes, adding 0 or ±60 mm/s vertical ball speed immediately after the second collision. Search only the remaining pitch commands, using the simulator as a teacher with exact state. Keep the prefix, other joints and original time to stop, allowing another final pose. The unaltered branch remains eligible.

| First editable command | Stronger .715, 10 | Of those within 50 mm, 5 | Weaker .555, 6 |
|---|---:|---:|---:|
| No change | 3 | 3 | 0 |
| Activation | 10 | 5 | 0 |
| First camera revision | 10 | 5 | 0 |
| After second impact using true time | 7 | 4 | 0 |
| Next public approach cue | 7 | 4 | 0 |

Four weaker drops had centered thirds. None of these searches found a pair there. This is a small selected sample and a finite search. It cannot prove an arm limit. A new [feedback learner](../cl1325_relay_lift/README.md) tests the information available at the first revision without seeing the future.

Run `python -m scripts.continual.pair_window`. Python CPU 10.39 s excluding compilation.
