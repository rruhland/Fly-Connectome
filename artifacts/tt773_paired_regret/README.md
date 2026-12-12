# Learn from a comparison of five movements after each game

After each historical parent game use its TT771 rehearsal grades to compare each alternative with the same original stroke. Search for a single interval in each of four ordered risk measurements, scoring a restored success as +1 and a broken success as −2. Apply the rules directly during the next game. The test grants access to training comparisons that would require a practice model between games.

| Rule | First attempts A / 152 | First attempts B / 144 | Repeat A after B |
|---|---:|---:|---:|
| Original | 134 | 126 | 134 |
| Carry | 132 | 127 | 138 |
| Lock after A | 132 | 126 | 134 |
| Equal loss cost | 133 | 131 | 141 |
| Learn from faults only | 133 | 124 | 133 |
| Shuffle paired evidence | 137 | 126 | 133 |

Stop. The guarded learner gained only one on the later block. The equal-cost control gained five but sacrificed four successes. Neither reached the transfer criterion. The previous manually chosen radial and range control scored 134 on the second block. The labels are all nominal, with the original recorded sequence of arrivals held fixed.

[Protocol](protocol.json) · [Report](summary.json) · [Code](../../scripts/experimental/tt773_paired_regret.py). The update and assessment took 0.23 CPU seconds in addition to TT771. Run `python -m scripts.experimental.tt773_paired_regret run`.
