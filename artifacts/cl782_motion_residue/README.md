# CL782 · A useful correction in simulated motion made real hold predictions worse

[Protocol](PROTOCOL.md) · [Causal replay](../../scripts/continual/motion_residue.py) · [Scores and individual attempts](results.json)

**Stop both corrections before control.** The linear memory cut error by 23% over the last four offers per stream. It beat reset, snapshot, shifted labels and simple controls even after removing its best offer. Yet predictions of net movement during two-interval holds got worse on both simulation and real logs. Associative recall helped the full real recordings but also hurt real holds.

| Prediction | Later sim error ° | Projected mm | Sim holds ° | Real error ° | Real holds ° |
|---|---:|---:|---:|---:|---:|
| Unchanged table response | .1697 | 1.369 | .0409 | .1851 | .1231 |
| Cancel last error | .2119 | 1.627 | .0563 | .2333 | .1848 |
| Recall | .1609 | 1.327 | .0464 | .1746 | .1334 |
| Recall reset | .1671 | 1.344 | .0524 | .1888 | .1314 |
| Recall frozen | .1680 | 1.371 | .0556 | .1793 | .1328 |
| Recall mismatched | .1753 | 1.331 | .0498 | .2003 | .1291 |
| Linear | .1313 | 1.103 | .0587 | .1875 | .1398 |
| Linear reset | .1549 | 1.226 | .0567 | .2574 | .2021 |
| Linear frozen | .1463 | 1.267 | .0623 | .1917 | .1511 |
| Linear mismatched | .2191 | 1.092 | .0710 | .2332 | .1518 |

Linear reduced simulated errors from .1702° to .1297° on rigid and .1693° to .1328° on flexible. It improved the first two simulated offers per history from .1531° to .1465°. On real logs it hurt the first two (.1586° to .1830°), then improved the final six (.1940° to .1891°). Projection uses a nominal lever, so even incorrect axis assignment can do well. Across the later 16 simulation offers, 77711 had no activation. Keep the empty record with no prediction metric. The remaining 15 supplied 761 two-read predictions including 91 holds. The eight [public Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) activations supplied 49 holds across seven activations. Average absolute errors per eligible attempt first. Adjacent windows overlap.

## What is being predicted

Use the [CL770](../cl770_response_population/README.md) mean joint response transferred from additional simulation of earlier table commands. At each read, subtract the expected effect of the issued increments from the observed shoulder, elbow and wrist displacement. Use the most recent three such errors to predict their sum over the next two reads. Form the target only after both measured increments and actual issued references are known. The actor sees no future commands. This tests predictability of residual displacement when a separate model accounts for commanded movement. The total future motion under unknown commands remains unknown. For a target held unchanged for both intervals, construct the forecast before the first write and check the net displacement directly against the encoder difference. It does not predict absolute path length or within-interval vibration.

Use the four independent [CL777](../cl777_feedback_memory/README.md) unmodified streams and a separate chronological real sequence. Each starts without bounce examples. Reload across offers. Recall uses up to eight past three-read sequences, with the closer sign for each, Gaussian weights at one count per component and a unit at zero. Linear uses ridge least squares with a unit penalty in counts. Snapshot learns through offer two and freezes the correction. Mismatch rotates labels across axes. The actor assumes uniform exchanges. Real sample times vary. Tests change current and later commands to verify prediction independence.

On public record 56, two significant shoulder reversals occurred in the terminal hold. The two-read net change ending at 733 ms was −.27°. Linear predicted −.15°, unchanged and recall both +.07°. The change ending at 799 ms was zero despite the last increment reversing. Linear predicted −.15°, unchanged and recall +.02°. Accurately forecasting the net change cannot by itself exclude an oscillation. These are previously examined logs with known limitations, including narrow movement ranges. No physical test or new command issued.

About 1.09 Python CPU seconds. Use the CL775 environment and public Git object.

```sh
python -m scripts.continual.motion_residue
python -m pytest -q tests/test_motion_residue.py
```
