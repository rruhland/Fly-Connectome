# CL1747 · Carry the camera registration across grips

**The wrist readout can track a change of grip while retaining much of the earlier calibration.** This is a projection from stored observations. Check actual movement in [CL1748](../cl1748_posture_play/README.md) and [CL1749](../cl1749_remount_response/README.md).

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/posture_evidence.py) · [Verification](../../scripts/continual/posture_evidence_score.py) · [Results](results.json) · [Tests](../../tests/test_posture_evidence.py) · [Hashes](files.sha256)

Estimate image vertical from the downward acceleration across completed flights. Estimate the wrist reader's bias separately from earlier apparent blade tilt minus encoder pitch and the wrist estimate. Use each median with the next wrist estimate to infer the new inclination. Fit settled response gain from ordinary issued and measured preparation angles, with a prior of one. Small corrections shrink more when the evidence is sparse. Approach the new target by up to .8° per offer, capped at ±1.5°. No new motion to measure the setup. No simulated true angles enter memory.

The evaluator applies the measured gain from each recorded preparation to the quantized change of target. Entries are mean projected absolute resting errors in degrees. Gain can change under different commands. This approximation cannot measure achieved play.

| Sample | Count | Original | Absolute | Drift | Unit gain | First evidence | Updating | Reversed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Earlier later offers | 20 | 1.188 | .537 | .499 | .584 | .521 | .372 | 1.960 |
| Newer later offers | 20 | .705 | .501 | .510 | .420 | .356 | .309 | .986 |
| CL1420 first after remount | 4 | .897 | .731 | 1.138 | .364 | .572 | .630 | 1.462 |
| CL1421 slower repeat | 4 | .897 | .450 | .850 | .450 | .855 | .680 | 1.317 |

The full learner improved every later offer on the earlier panel and regressed on none of the newer ones. Calibration on the remount archive is less reliable. On CL1420 it worsened four of six later cases originally within half a degree. Assuming unit gain beat the fitted gain on both four-remount samples. Retain the slower failure alongside the normal-rate result. Analysis used 1.86 CPU s.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
.venv/bin/python -m scripts.continual.posture_evidence_score
.venv/bin/python -m pytest -q tests/test_posture_evidence.py
```
