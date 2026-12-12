# Forecast a bounce before moving the arm

On one TT811 opening the ball was falling at cue +10 and the ordinary estimate extrapolated below the table. On the three historical TT806 panels, take every incoming +6 sighting below 1.10 m and faster than 1 m/s downward, with inward speed above .85 m/s. This includes 18 real successes and 14 failures. The test does not cover every low post-bounce arrival.

Run the TT766 movement field until release. During descent project a table bounce before querying the field. Compare a fixed physical estimate to a seven-feature regression of the residual toward the later inbound observation. For continued training, assign one unit per win and four per fault distributed across that approach's eligible sightings. No native state enters the regression.

| Nominal replay | Legal of 32 | Gained | Lost |
|---|---:|---:|---:|
| TT806 | 18 | 0 | 0 |
| Switch without rebound | 17 | 1 | 2 |
| Fixed rebound | 22 | 4 | 0 |
| Reset each game | 19 | 1 | 0 |
| Success only | 21 | 3 | 0 |
| Carried | 20 | 3 | 1 |

The model reproduced all original outcomes. In the later two panels the carried height error fell to 16.3 mm from 20.3 mm with the fixed bounce. Only the fixed movement passed the return gate. Rehearsal cost 10.5 CPU seconds. [Native check](../tt814_rebound_games/README.md) · [Summary](summary.json) · [Protocol](protocol.json) · [Code](../../scripts/experimental/tt813_bounce_transfer.py)

Run `python -m scripts.experimental.tt813_bounce_transfer run`.
