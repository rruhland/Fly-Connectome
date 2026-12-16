# CL371 · The wrist gain replicated and a sign rule matched it

[Plan](PROTOCOL.md) · [Opening capture](../../scripts/continual/lesson_repeat.py) · [Control comparisons](../../scripts/continual/lesson_repeat_trials.py) · [Scoring](../../scripts/continual/lesson_repeat_score.py) · [Record](results.json) · [Tests](../../tests/test_lesson_repeat.py)

Use 32 previously allocated CL169 and CL255 cards in a shuffled order, disjoint from the CL366 demonstrations and CL370 test. Requested half is separately shuffled and balanced. The first launch supplies an experience. Each subsequent playable opening receives one update from the unmodified preceding attempt. Card 12015 went long before a playable delivery on each mount. Preserve the original slot, give it no award or arm failure and carry no update from it. This leaves 30 scored receivers per condition, including one following the invalid serve. There were 26 readable lessons per condition.

The same CL370 coefficient map and nominal servo are used throughout. The wrist readout keeps only two of the ten learned terms, both on wrist roll. The single-joint alternative keeps the pair with the largest combined magnitude, computed afresh for each observation. All controls act on the same captured state within a receiving condition. Every original action before recovery and native opening outcome was checked.

| Control | Normal legal / stable | +.11 rad | −.11 rad |
|---|---:|---:|---:|
| Frozen | 20 / 16 | 14 / 10 | 18 / 11 |
| Mean imitation | 19 / 15 | 18 / 15 | 14 / 9 |
| Learned wrist | 20 / 16 | 17 / 14 | 21 / 16 |
| Reverse wrist | 20 / 16 | 12 / 8 | 13 / 11 |
| Lateral error sign × .065 rad | 18 / 15 | 17 / 14 | 21 / 16 |
| Geometric impulse estimate | 20 / 16 | 19 / 15 | 21 / 16 |
| Largest joint | 19 / 15 | 16 / 13 | 20 / 15 |
| Always +.065 rad | 17 / 14 | 11 / 8 | 21 / 16 |
| Always −.065 rad | 20 / 16 | 17 / 15 | 14 / 10 |
| Wrist from a matched shuffled experience | 20 / 16 | 17 / 14 | 20 / 15 |

Across the shifted settings, the wrist update saved seven and displaced one. The six net gains include two following faults and four following wins. The net gain at positive rotation came entirely from right goals, the negative rotation gain entirely from left goals. Normal results were preserved. The largest-joint readout displaced two normal wins, exceeding the limit. Stable means legal at nominal and both ±1 mm vertical shifts.

**What information mattered?** Match the donor card and request exactly while crossing three donor grip settings with each receiver. Equal weighting of all donor settings is the exact expected score if the previous grip is independent of the current one. It gave 32 legal / 24 stable across the two shifted conditions. Alignment reached 38 / 30. This supports using a relevant past observation when the grip persists. A matched shuffle within grip, requested half and readability changed 29 of 30 donor identities in each condition and gave 37 / 29. It is an offline comparison. The sign-only rule reached the same 38 / 30 as learned wrist. No advantage for the fine details of that particular stroke or the learned correction magnitude has been established. On reverting to normal, carrying a negative-rotation observation lost three wins. The positive-rotation observations preserved counts. These are overlapping histories and paired counterfactuals. No autonomous stream, retention or streak claim.

Sol 6.2 high reviewer lesson_challenge independently identified the sign and donor confounds and proposed crossed and matched shuffled feedback. The primary implemented and evaluated them. Agent usage cost unavailable.

Reproduce with `python -m scripts.continual.native_batch lesson_repeat 0 1 2` followed by the same command for `lesson_repeat_trials` and `python -m scripts.continual.lesson_repeat_score` under CL161 settings. Successful captures and 2,912 evaluated branches took 496.08 CPU seconds. Batches took 148.38 and 73.65 seconds elapsed. Excludes an interrupted first capture that assumed a playable feed on every card. The corrected run verifies the absent delivery separately.
