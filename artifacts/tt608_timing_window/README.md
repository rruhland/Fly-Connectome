# Does a stroke that tolerates timing error also transfer better?

**Stop the timing filter.** The 13 center movements that worked one control early and late earned 75.0% mean success on neighboring shots. Six that failed one or both timing probes earned 66.7%. The 8.3 percentage point difference fell below the specified 15. Only one family contained both types, and those two movements tied on its neighboring shots. One of 20 movements could not be advanced without violating a rate limit, so it belongs to neither group.

| Center movement | Laws | Neighbor returns | Mean success per law | Mean change vs TT553 |
|---|---:|---:|---:|---:|
| Succeeds early and late | 13 | 37/50 | 75.0% | −15.4 pp |
| Fails at least one | 6 | 14/20 | 66.7% | +25.0 pp |
| All, including infeasible | 20 | 54/74 | 72.5% | −3.8 pp |

The groups encountered different families. Among original TT553 faults only, success averaged 70.0% and 66.7%. A robust-looking return could just come from an easier family. This small historical comparison cannot establish an effect of optimizing timing tolerance.

## Physical check

Take all 20 previously legal nonzero center movements of modes 1, 2 and 4 on [TT583](../tt583_neighboring_arrivals/README.md). Reissue signed TT573 commands from each original launch. At the public cue, save a native training snapshot. In the timing probes interpolate the original cumulative command path for the first eight controls so the new reference reaches exactly the original seventh or ninth reference. Keep each increment inside joint and rate limits and reserve enough remaining movement to reach that reference. Then continue the original signed movement with its one-control offset. Dropping the first command would have also displaced the reference. At 60 Hz the shift is about 16.7 ms. All 20 original signed tapes reproduced native events through the target award. The 39 feasible shifts all resolved on the same incoming physical ball as their original. Total runtime for these 59 probes was 28.7 CPU s excluding initialization.

The new trials use signed tapes for training diagnosis only. The neighboring outcomes are archived closed-loop movement responses to separate physical flights, with four requests per family and missing offers kept in the ledger. The background on [reward-weighted motor learning](https://www.jmlr.org/papers/v11/theodorou10a.html) motivated asking whether to reward success across timing changes. We did not train that objective after the pilot failed.

[Assignment](protocol.json) · [Results](summary.json) · [Timing and replay](../../scripts/experimental/tt608_timing_window.py) · [Comparison](../../scripts/experimental/tt608_report.py)

```bash
python -m scripts.experimental.tt608_timing_window design
python -m scripts.experimental.tt608_timing_window run
python -m scripts.experimental.tt608_report
```
