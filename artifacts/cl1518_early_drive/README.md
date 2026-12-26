# CL1518 · Prepare from the first permitted step

[Protocol](PROTOCOL.md) · [Training](../../scripts/continual/response_preload.py) · [Weights and grades](fit.json) · [Tests](../../tests/test_response_preload.py)

**Practice advanced to [active simulation](../cl1519_preload_play/README.md).** A new component adds a movement common to the pitch joints and one scaled by each joint's learned response. The 16 coefficients are shared across shoulders, elbows and wrists. Their inputs are the current public estimate of time remaining in the first rebound and the arm response estimated through previous movements. No table or arm identifiers, teacher targets or online search. The added term uses the table-derived response initially. The underlying player has prior bounce practice.

Start at the normal optical permission. Apply changes of at most five counts to the old requested increment, keeping the same seven or four count request-transition limit as appropriate, eight-count step limit, both travel ceilings and expiry. A ceiling can truncate an increment more abruptly. [CL1519](../cl1519_preload_play/README.md) counts those events in live simulation.

| All training records | Opens | Pairs | Hits | Mean squared change of issued pitch step |
|---|---:|---:|---:|---:|
| CL1442 | 26 | 2 | 28 | 13.16 |
| Early adjustment | 29 | 5 | 34 | 8.56 |
| Initial response only in the new term | 24 | 3 | 27 | 8.35 |
| Exchange shoulder and elbow in the new term | 24 | 3 | 27 | 8.28 |

All three gained pairs came from the first room, on 150201 twice and 150202 once. One previous opener was displaced on 150231. Scores stop at three consecutive powered hits from contact two. There were no triples. Use all 20 CL1502 records plus the 12 CL1508 inward variants, totaling 20 distinct seeds. This is assisted training on the historical observations and body learning histories. The original motion was reconstructed exactly on all records, with 101 contacts within 8.1e−14. Only [CL1519](../cl1519_preload_play/README.md) lets the altered action change the following camera inputs and learned response.

Run `python -m scripts.continual.response_preload` with the output absent.
