# CL292 · Five known strokes expose additional legal exits but rarely add contact

[Protocol](PROTOCOL.md) · [Ranked readout](../../scripts/continual/stroke_options.py) · [Trials](../../scripts/continual/option_trials.py) · [Scores](results.json)

Retrieve the top five CL242 strokes, one per distinct source arrival. Apply the union of choices from both configurations in each configuration, regenerating joint increments from the actual starting reference. The prepared configuration uses the common posture until the first incoming estimate, then recovers toward the CL291 practice median. No dedicated low stroke here. The original and prepared histories share the same camera input and opponent response. All 114 original outcomes and 48 CL291 ordinary controls reproduced.

| Start and group | Legal at ranks 1–5 | Any legal | Stable first → any | Touch first → any |
|---|---|---:|---:|---:|
| Original A / 55 | 40, 35, 35, 29, 29 | 43 | 36 → 42 | 44 → 45 |
| Original B / 30 | 17, 17, 14, 15, 14 | 21 | 13 → 20 | 26 → 26 |
| Original C / 29 | 17, 14, 14, 15, 14 | 21 | 14 → 18 | 25 → 25 |
| Prepared A / 55 | 38, 28, 30, 28, 26 | 39 | 31 → 38 | 44 → 45 |
| Prepared B / 30 | 16, 11, 13, 12, 10 | 20 | 14 → 18 | 23 → 24 |
| Prepared C / 29 | 16, 12, 12, 15, 14 | 20 | 11 → 17 | 24 → 24 |

The first choice differed on 13/114. Moving from the original to the prepared stance with the original first demonstration saved five and displaced seventeen. Selecting again in the prepared stance recovered eight without loss, leaving 70 vs 74. Of 319 original wins across the five candidates, 250 persisted under the changed stance. In the reverse direction 255 of 281 persisted. These sets differ because the top five can change.

**Any is a hindsight bound.** Both configurations meet the threshold for testing a learner. Much of the room is in legal departures once contact exists. A selector cannot fix most misses in this set. Keep group A for practice only. Run option_trials in scripts.continual with 0, 1 and 2, then option_score under CL161 settings. The 2,504 native branches used 108.32 CPU seconds.
