# CL934 · The first outgoing reading did little to predict the reply

[Protocol](PROTOCOL.md) · [Predictor](../../scripts/continual/reply_effect.py) · [Evidence](results.json.gz) · [Tests](../../tests/test_reply_effect.py)

[CL932](../cl932_pace_credit/README.md) found no changes to the immediate award on the first differing strokes. Of 21 paired launches where both players won that stroke, the learned pace won two of the next shots that waiting lost and lost five that waiting won. On the first inward packet of that next shot the median five-joint distance from ready was .00062 rad for both players. The next bounce shifted by a median 138 mm in the horizontal plane. Recovery position alone seems an unlikely explanation. This comparison cannot separate a changed delivery from the different movement the player makes on it.

Each of 136 follow-ups offered a public outward optical observation at or beyond the net, a median 36 cycles ahead of the inward observation. Using 272 earlier examples and then completed outcomes, predict the next six-coordinate cue and fault probability. The outcome comes from the legal receipt. Native placements verify it separately. Defer the write one extra example for causal ordering. Runs never train on their paired alternative.

| Predictor | Scaled cue RMSE | Fault Brier error |
|---|---:|---:|
| Cue and outgoing reading | 1.4406 | .1412 |
| Cue only | 1.4430 | .1420 |
| Frozen | 1.4410 | .1380 |
| Restart | 1.4758 | .1497 |
| Scrambled outgoing distances | 1.4291 | .1438 |
| Mean | 1.4920 | .1410 |

On the 21 paired changes the error was .72357 versus .72384 assuming no difference. Reject this local predictor for action selection. The observation arrives after the action. Even good prediction at that time would require a way to anticipate how the action changes the outgoing flight.

Run `python -m scripts.continual.reply_effect`. Recorded CPU 2.79 s.
