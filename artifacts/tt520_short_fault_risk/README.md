# Can the arm recognize a short return before contact?

On 24 previously recorded games played by the retained direct-joint arm, 14 of 170 eligible receives ended with a bounce on the arm’s own half. The nearest-neighbor predictor ranked seven of those 14 in its highest-risk 34 receives. The remaining 27 flagged receives had other outcomes. The arm can recognize some risky approaches early enough to act, but this ranking alone does not establish which motor adjustment would help.

| Predictor | Brier score (lower is better) | ROC AUC | Short faults in top 34 |
| --- | ---: | ---: | ---: |
| Constant practice frequency | 0.0764 | 0.500 | No ranking |
| Four-variable optical/body geometry | 0.0904 | 0.652 | 7 |
| Local camera, encoder and recent joint-command history | 0.0737 | 0.652 | 7 |

The practice set comprised 270 receives, including 30 short faults, from 46 ordinary release origins. The local predictor chose eight neighbors by holding out entire practice origins. No generated trajectory families entered training. The evaluation replayed the 24 TT519 incumbent streaks and checked recorded events, placements and actions exactly. All features were available before impact. This retrospective analysis measured prediction only. No policy weights changed and no exam starts were spent.

[Protocol](protocol.json) · [Machine-readable results](results.json) · [Independent game scores](../tt519_fresh_replication/README.md)
