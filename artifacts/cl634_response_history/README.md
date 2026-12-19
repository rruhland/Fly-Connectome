# CL634 · Remembering how often a motor response occurred hurt active play

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/response_history.py) · [Verifier](../../scripts/continual/response_history_score.py) · [Results](results.json) · [Tests](../../tests/test_response_history.py)

Use the same eight complete development starts as [CL620](../cl620_drive_rally/README.md). The evaluator switches the applied increment scale every 98 ticks, including recovery, among .69, 1.31 and 1.00. The assisted rolling player revises from the camera and carries its optical learning. The observer receives initial alignment, encoders, its internal reference and its own requests. It never receives the applied reference after alignment, the scale or the change times. The native harness alone uses the hidden mapping.

CL620 carried the final belief from the previous point. Here each movement adds one fractional count distributed according to the posterior on the next tick. Add 24 units of the original prior, then normalize. Reopen this distribution at each new point and use it each time the observer refreshes two percent of its hypotheses. Thus each observation can influence the next choice and the long-term prior. There is no threshold for learning.

| Memory | Returns by complete start | Sum | Median | Immediate failures |
|---|---|---:|---:|---:|
| History | 3, 0, 4, 3, 0, 4, 1, 1 | 16 | 2 | 2 |
| Clear counts per game | 3, 0, 0, 3, 0, 2, 1, 3 | 12 | 1.5 | 3 |
| Rotate counts five bins | 2, 5, 3, 3, 0, 1, 2, 1 | 17 | 2 | 1 |
| Flat prior | 1, 0, 2, 1, 0, 2, 2, 5 | 13 | 1.5 | 2 |
| CL620 reset to static prior | 3, 7, 2, 3, 0, 2, 1, 3 | 21 | 2.5 | 1 |
| CL620 final belief | 3, 1, 2, 1, 0, 2, 2, 1 | 12 | 1.5 | 1 |
| CL620 uncompensated | 2, 0, 0, 0, 0, 1, 1, 0 | 4 | 0 | 5 |

**Stop the histogram.** The gain over clearing counts vanishes on removing start three. The improvement vs flat reverses on the second half. Flat starts with a tie, so the first maximum is .60. It is a weak comparison. The strongest prior control initializes at nominal and still adapts during play. Its seven returns on start two became zero with history, even though the latter estimated .70 against actual .69 at that opening. A better initial estimate alone cannot guarantee the same future play.

Mean absolute scale error on moving ticks after each switch or start tells a second story. The first moving tick and groups 1–3, 4–7, 8–15 and 16 onward scored .401, .360, .272, .209 and .263 with history vs .367, .347, .252, .188 and .139 for CL620 reset. The histories and numbers of transitions differ between players. At the last opening, 1.31 had already occurred. History estimated 1.00 at cue and .60 seven ticks later. The count memory also learns from its own incorrect estimates and weights long motions heavily. Its failure does not settle which of these causes dominates. Do not tune the histogram on this panel.

All 32 new complete games were independently replayed against native joints, actions, events, placements and counts. Recomputed the observer from sent requests and public encoders and checked every opening prior. The opponent returned all 58 legal new shots. With history, 13 of 16 replies changed multiple dimensions, six repeatedly. The 16 included 11 regular, one arc and four depth replies. No coverage or 99% reliability claim. History policy p99 was 3.37 ms with 4 of 2,684 ticks over 16.67 ms. The full simulated loop exceeded that interval on 581 ticks under concurrent load. No ordinary median update or hardware trial.

The initial batch attempted to pin the current study's as-yet unwritten results because the archive path was rebound. Stopped the remaining workers and fixed the archive path before repeating the same comparison. Run `python -m scripts.continual.native_batch response_history 0 1 2 3`, repeat with slots 4 through 7 and run `python -m scripts.continual.response_history_score`. Primary implementation and verification. Recorded successful worker and audit CPU time 608.75 s.
