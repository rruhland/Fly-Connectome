# CL865 · One release stayed live for 30 seconds under four different estimators

[Protocol](PROTOCOL.md) · [Extension](../../scripts/continual/diverse_ends.py) · [Replay](../../scripts/continual/diverse_ends_score.py) · [Scores](results.json) · [Checks](../../tests/test_diverse_ends.py)

Reissue each open [CL864](../cl864_body_diversity/README.md) release from its own original state. Require the full earlier trace, detector stream and contacts to match before scoring later images. A ball still in flight at eight seconds can have its measured rise updated. Keep the original two-second movement and common 500 ms post-expiry tests. Include the extension expiry measurements separately in the records.

| Prior | Active | Near 16 cm | Runs ≥8 | Median / best | Still open |
|---|---:|---:|---:|---:|---:|
| Broad online | 112 | 21 | 1 | 2.5 / 92 | 1 |
| Broad frozen | 46 | 29 | 2 | 2.0 / 19 | 0 |
| Narrow online | 125 | 32 | 2 | 2.0 / 93 | 1 |
| Narrow frozen | 50 | 32 | 3 | 2.0 / 21 | 0 |
| Cold | 107 | 22 | 1 | 3.0 / 92 | 1 |
| Wrong association | 107 | 11 | 1 | 2.5 / 92 | 1 |

On 86402 both online priors, cold and the wrong association remained live at 30 seconds. All four figures are lower bounds. Both frozen models had already failed. This one release shows an advantage for updating under this particular combination. It offers little discrimination between training distributions. On 86410 the narrow online and narrow frozen trials both ended at the edge. Report all eight drops per role including the missed start. No fresh qualification, unassisted skill transfer or physical claim.

Use the CL864 environment and run `python -m scripts.continual.diverse_ends`, `python -m scripts.continual.diverse_ends_score` and `python -m pytest -q tests/test_diverse_ends.py`. Final generation used 207.55 Python CPU seconds and final scoring another 23.23 s excluding Node and an earlier failed comparison between in-memory tuples and archived lists. Compare the serialized forms exactly before accepting any extension.
