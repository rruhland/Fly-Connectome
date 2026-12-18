# CL591 · Use table experience before the first impact

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/unmasked_axis.py) · [Verifier](../../scripts/continual/unmasked_axis_score.py) · [Evidence](results.json) · [Tests](../../tests/test_gravity_axis.py)

Applied [CL588](../cl588_gravity_axis/README.md) without withholding any ball observations. For each new combination every controller starts separately with no drop experience. The camera pair, simulated release, arm and environment match within a column. CL543 assisted supplies height and placement. The success rule uses the observed approach and a table-learned vertical coefficient with no prescribed effort or outgoing goal. The empty inverse retains the tool response. The static survey, registered camera geometry, learned body map, starting pose, encounter clock, gravity choice and assumption about removing the average stroke remain. This is a transfer demonstration with engineered structure. A general learner selecting its own decomposition remains open.

| Qualifying flights | High A | High B | Shifted A | Shifted B | Total |
|---|---:|---:|---:|---:|---:|
| Success slope | 11 | 5 | 11 | 5 | 32 |
| Empty joint inverse | 5 | 6 | 3 | 6 | 20 |
| Shuffled slope | 3 | 6 | 3 | 6 | 18 |
| Explicitly assisted | 3 | 7 | 3 | 3 | 16 |
| Fixed effort | 11 | 5 | 12 | 11 | 39 |
| Frozen joint inverse | 11 | 5 | 14 | 5 | 35 |
| Failure slope | 11 | 6 | 7 | 11 | 35 |
| Stationary | 2 | 2 | 3 | 2 | 9 |

All first proposals occurred at tick 10 for the success rule, about 167 ms after release. The first encoder difference of at least two counts vs aligned stationary appeared 29.2, 37.5, 31.2 and 37.5 ms before the earlier of the paired impacts. There were only one or two eligible encoder samples. Maximum motor p99 reached 8.27 ms and maximum full simulation loop p99 was 286 ms under competing work. See [isolated replay](../cl592_axis_rehearsal/README.md).

The practiced inverse and correct vertical association each helped in aggregate on both rigs and after removing their strongest gain. Both comparisons reversed on both B releases. The A and B columns change initial height, velocity, roll sign and damping together, so do not attribute the reversal to any one cause. The two B runs reached at least .22 m rise on the first two flights and ended on the rim or underside. A drop surviving longer can still score fewer qualifying flights. The success rule reached six seconds on shifted A with 11 flights, while frozen ended at 4.78 seconds with 14. Online improvements and the advantage of using only successful table strokes both failed replication. Fixed .1 m/s won by seven overall. Keep the targeted and fixed controllers as controls.

For provenance, the worker filename originally overlapped CL429. Preserved CL429 unchanged and relocated the byte-identical CL591 worker to unmasked_axis.py, updating the path in its 32 manifests before verification. The SHA-256 values and underlying recordings did not change.

Use CL524 settings and run `python -m scripts.continual.native_batch unmasked_axis 0 1 2 3` first. Run `python -m scripts.continual.unmasked_axis_score`. Primary implemented and verified this study. Reported CPU seconds were 684.16.
