# CL192 · The learner needs access to earlier skills

[Protocol](PROTOCOL.md) · [Action and prefix audit](../../scripts/continual/choice_limits.py) · [Results with case IDs](results.json)

The three choices given to [CL191](../cl191_stroke_reuse/README.md) could solve only one of ten high, wide arrivals in its separate panel. The nine earlier preparation and stroke combinations plus refreshed pan and lift could solve **seven of ten**. Every win by either adapted stroke already had some successful historical option. The new strokes reached difficult practice targets but did not expand this test repertoire. All ceilings below assume hindsight. The stock tape and scoring matched across sources.

| Available options | 22 earlier, nominal / three heights | 10 separate, nominal / three heights |
|---|---:|---:|
| Frozen CL191 choice | 5 / 1 | 1 / 1 |
| Best of three CL191 actions | 12 / 5 | 1 / 1 |
| Also allow unretimed strokes | 14 / 8 | 1 / 1 |
| Historical 11 | 16 / 14 | 7 / 5 |
| Union | 16 / 14 | 7 / 5 |

## When must a better choice be made?

Take the CL161 mixed player as the reference on all earned arrivals. A later save requires a winning alternative with the same issued joint commands through the end of preparation, within 1e−10. An early save has a winner only under a different preparation. Missing means neither that player nor the 11 historical options won. Stability requires the same tape to succeed at nominal and both ±1 mm starting ball heights. This is a less demanding test than CL191's nine heights.

| Inputs | Mixed wins | Early save | Later save | Missing |
|---|---:|---:|---:|---:|
| Earlier 103 | 52 | 17 | 8 | 26 |
| Separate 52 | 31 | 10 | 4 | 7 |
| Earlier 103 stable | 41 | 16 | 9 | 37 |
| Separate 52 stable | 23 | 4 | 10 | 15 |
| Earlier wide 28 | 5 | 8 | 3 | 12 |
| Separate wide 10 | 3 | 2 | 2 | 3 |
| Earlier wide 28 stable | 3 | 8 | 3 | 14 |
| Separate wide 10 stable | 2 | 1 | 2 | 5 |

The wide rows are subsets before exclusions of practice launches. The complete groups have 63 and 27 unique launches. With uniform weighting over the 11 labels, 349 of 426 separate nominal failures had an alternative win and all 146 wins had a losing alternative. The 10 wide arrivals had 55 of 88 such failures. These counts include correlated options. A single failure rarely identifies which alternative to try.

**Decision.** Four of the seven separate wide nominal losses had a viable option, meeting the gate for studying choice. Only three of eight losses at three heights did. Prioritize a learner that preserves access to existing movements and measures displaced wins. Keep motor coverage as a separate limitation. Hindsight cannot show that a public cue actually distinguishes the correct preparation. No deployment change or new games.

Run `python -m scripts.continual.choice_limits` to validate the archives and reconstruct the tables. Computation took .003 CPU seconds excluding archive loading and checks.
