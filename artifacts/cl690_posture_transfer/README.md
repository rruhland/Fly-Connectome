# CL690 · Changing the movement's starting point recovered many contacts but few new wins

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/moving_archive.py) · [Verifier](../../scripts/continual/moving_archive_score.py) · [Evidence](results.json) · [Tests](../../tests/test_donor_precision.py)

Historical_actions identified a source of distinct learned movements. Retain the first stable action per source and arrival. There are 43 CL232 and 40 CL239 examples on 50 distinct approaches. CL239 used future flight information to teach the actions. Only the original public forecast and recorded joint history are available for learning. The reference reconstruction checks CL232's original commands and the corrections. Some row-zero readings in CL232 exceed joint limits. Use the actual starting encoder readings saved in the cut for both archives and check adjacent angle changes. The first implementation supplied one fewer action than readings to the history encoder. Appending an unused last action aligns each reading with its preceding command. No results were recorded in the failed run.

Test 93 CL510 native interventions with disjoint launch IDs, fixed practiced inverse, encoder feedback and assisted forecast. Relative transfer asks for the recorded movement from the new starting reference. Absolute transfer absorbs the start difference over the first half of the movement and preserves the requested final position. Measured uses the observed encoder trajectory with no target lag. The rotated comparison permutes cues including duration. Stable requires legal outcomes at nominal and ±1 mm.

| Source and transfer | Hits | Legal | Stable | Stable saves of CL673 faults | Prior nominal wins lost |
|---|---:|---:|---:|---:|---:|
| CL673 stable examples | 89 | 69 | 59 | 0 | 0 |
| CL232 relative | 43 | 14 | 7 | 0 | 55 |
| CL232 absolute | 74 | 46 | 35 | 0 | 24 |
| CL232 measured | 75 | 43 | 33 | 0 | 26 |
| CL232 rotated | 7 | 0 | 0 | 0 | 69 |
| CL239 relative | 49 | 3 | 2 | 1 | 67 |
| CL239 absolute | 77 | 38 | 30 | 3 | 34 |
| CL239 measured | 78 | 34 | 23 | 2 | 38 |
| CL239 rotated | 13 | 1 | 0 | 0 | 68 |

The absolute variants together saved three ordinary later shots in hindsight across three launches. All were beyond relative and rotated. Four were required. Stop before training a selector. The three baseline arms reproduced all original scores and commands, and every new nominal decision was reissued. This comparison does not evaluate all alternative demonstrations.

Run `python -m scripts.continual.native_batch moving_archive 0 1 2 3` then `python -m scripts.continual.moving_archive_score`. Primary implementation and analysis. CPU 113.46 s.
