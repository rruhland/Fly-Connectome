# CL1283 · Associate pitch movements by learned joint response

[Protocol](PROTOCOL.md) · [Code](../../scripts/continual/motor_order.py) · [Results](results.json) · [Tests](../../tests/test_range_policy.py)

Use the first three coefficients of the shoulder and elbow response already estimated by CL1272 to order those two axes. Retain wrist identity. Within each held-room fold, learn a common movement law initialized from CL1282 individual fits on other rooms. Optimize for retained earlier hits, fourth approach energy and command smoothness on both response models. Evaluate the same commands under the alternate response from the fork. The order remains determined by the observed body.

| Controller | CL1272 second / pair / triple | Alternate elbow |
|---|---:|---:|
| Ordinary | 13 / 11 / 0 | 13 / 10 / 0 |
| Fixed axes | 12 / 7 / 0 | 12 / 7 / 0 |
| By learned response | 13 / 10 / 1 | 13 / 8 / 0 |
| Opposite order | 12 / 1 / 0 | 12 / 1 / 0 |
| Nearest with reassignment | 13 / 2 / 0 | 12 / 2 / 0 |

Ordering helped, but the gain at 125303 came with a lost pair at 125315. No triple survived the alternate elbow. End this motor family here. Prioritize the ability to react to changed observations after the intervention instead of relying on first-approach timing across multiple contacts. All limits of the CL1282 archived playback apply. No change to ordinary play.

Run `python -m scripts.continual.motor_order`. Worker CPU 61.26 seconds.
