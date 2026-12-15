# CL226 · Which past measurements helped the next start?

[Protocol](PROTOCOL.md) · [Interventions](../../scripts/continual/arrival_writes.py) · [Scorer](../../scripts/continual/arrival_write_score.py) · [Results](results.json) · [Panel A](panel-0.json) · [Panel B](panel-1.json)

Take the [CL225 online games](../cl225_path_games/README.md) in order. Feed earlier camera measurements from those games to parallel observers. At the first earned shot of the next game, compare the actions they would take at the same native state. All observers use the same 248 practiced movements. Cold starts the camera correction from zero. Frozen has the 103-shot prior, equivalent to a launch reset at the first earned cue. Each selective observer sees the measurements from the actual online player's wins or faults. Only that actual trajectory supplies the history for the next game.

The actual player had 23 win and 15 fault observations on A, 11 and 13 on B. No measurement from a tested start enters before its own decision. Four starts ended on the opening. All 28 remaining first earned shots reproduced the original and both CL225 scores. Nominal wins are tested at ±1 mm too.

| Observer | A legal / stable of 15 | B legal / stable of 13 | First five A / B | Median public error in mm A / B |
|---|---:|---:|---:|---:|
| Original player | 9 / 9 | 5 / 5 | 3 / 2 | — |
| Frozen | 8 / 7 | 6 / 3 | 4 / 3 | 30 / 33 |
| Cold updating | 7 / 6 | 7 / 5 | 1 / 2 | 56 / 58 |
| Wins only | 11 / 8 | 7 / 4 | 4 / 3 | 26 / 33 |
| Faults only | 11 / 8 | 7 / 2 | 4 / 3 | 35 / 47 |
| Mirror online change around frozen | 9 / 6 | 8 / 4 | 4 / 3 | 31 / 32 |
| Mean residual over frozen | 8 / 6 | 5 / 4 | 3 / 1 | 47 / 64 |
| Online | 12 / 8 | 7 / 2 | 4 / 3 | 35 / 50 |

**The acquired camera prior helped early.** It earned 4 and 3 compared with 1 and 2 for cold in the first five eligible starts, meeting the narrow acceleration screen. The first eligible start itself favored online on A and cold on B. Frozen tied online on the first five. This demonstrates early value of previous training in one component. It cannot establish faster acquisition of table tennis from scratch.

**Evidence for subsequent writes was weaker.** The full history improved nominal scores over frozen by four and one with no displacement. All four A rescues changed the result after contact. The B rescue changed the selected path and made contact. The number of stable wins was tied overall. Reversing the forecast displacement at equal magnitude made one more return than online on B. Excluding wins or excluding faults each cost one net return in A and none on B. Neither class passed the replication rule.

Error here is the norm of the horizontal and vertical forecast errors and time scaled at 4 m/s against a later public estimate. Online had higher median error than frozen in both panels. Outcomes on sensitive trajectories can improve even as this metric worsens. Report the signed changes separately from the aggregate error. This also cautions against interpreting the last four CL224 rescues as evidence of more accurate prediction.

Reproduce from the repository root in the CL161 environment via `python -m scripts.continual.arrival_writes 0`, then panel 1 and `python -m scripts.continual.arrival_write_score`. 506 native branches and 22.64 worker CPU seconds using the earlier CL221 cuts. These interventions reuse the original starts. The outcome counts are paired and the two panels are small.
