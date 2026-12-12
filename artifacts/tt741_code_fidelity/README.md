# Separate movement execution from movement prediction

**A supplied 40-value representation repaired 17 of 24 actual misses and retained 20 of 20 successful controls. Predicting it from the first sight alone repaired seven and lost one.** All 44 cases come from TT738. This selected set includes every TT708 failure but only the successful openings as controls.

| Fraction supplied by the prediction | Legal | Of 18 coach rescues | Extra gains beyond coach | Old controls retained |
|---|---:|---:|---:|---:|
| 0% | 37 | 16 | 1 | 20 |
| 25% | 35 | 14 | 1 | 20 |
| 50% | 32 | 12 | 1 | 19 |
| 100% | 26 | 6 | 1 | 19 |

Fit a local affine readout from the first optical cue on the same 960 prior teacher movements. Interpolate the resulting prediction with the supplied compact movement before decoding. Only the last row uses a prediction available entirely at decision time. Every movement uses actual encoder feedback for twenty joint commands. The first three rows are training diagnostics using information obtained after the cue. The fourth uses the saved public camera measurement on an identical physical approach.

All 44 coach tapes were verified on replay, then all 176 new interventions were independently reissued from the saved native cue with matching event digests, arrival identity, duration and award. The compressed movement additionally solved case 26 and lost 36 and 43. [TT740](../tt740_movement_code/README.md)'s corresponding modeled grade agreed on 42/44. Total cost 384.3 CPU seconds. No new complete games or clearance claims. The successful tolerance test permits [learning the representation](../tt742_refresh_code/README.md).

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt741_code_fidelity.py)

```bash
m=scripts.experimental.tt741_code_fidelity
for i in 0 1 2 3; do python -m "$m" "$i" & done
wait
python -m "$m" report
```
