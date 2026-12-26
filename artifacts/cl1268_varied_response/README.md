# CL1268 · Recognize a mismatch under the same commands

[Protocol](PROTOCOL.md) · [Training](../../scripts/continual/varied_response.py) · [Results](results.json) · [Offline check](../../docs/reconstruction/BOUNCE_CHECKS.md#compare-early-movement-with-simulated-practice)

Repeat [CL1267](../cl1267_matched_recall/README.md) after practicing simulated motion independent of the bounce policy. Per condition, use 96 histories for fitting two five-tap responses without body IDs, and another 96 for calibrating thresholds. Narrow uses common changes of up to eight counts on the pitch axes. Broad samples each axis independently with larger simulated changes. Both include quiet and signed vibration conditions. No new physical movement.

| Practice | Feedback intervals | Threshold in degrees | Recorded flagged | Each of six matched simulations | Regular balanced play |
|---|---:|---:|---:|---:|---:|
| Narrow | 2 | .05857 | 6/8 | 0/8 | 0/31 |
| Broad | 2 | .05506 | 6/8 | 0/8 | 0/31 |
| Narrow | 5 | .07261 | 7/8 | 0/8 | 0/31 |
| Broad | 5 | .07470 | 7/8 | 0/8 | 0/31 |

Both leave 54 and 58 unflagged at two intervals, only 54 at five. Omitting 56 leaves 5/7 and 6/7 and zero simulated flags. The wider changes alone earn no credit. Practice distribution and threshold calibration both changed from CL1267. This recognizes an error relative to a specific simulated family. It does not identify the cause, test another real arm or imply that a visual model should change. [CL1269](../cl1269_body_camera/README.md) checks the latter.

The standalone check uses the narrow fit on raw CSV values. On activations 51–58 it gave the same decisions as scored quantized replay. The elbow had the largest mean absolute increment mismatch over five intervals in seven, the wrist in 56. Limit diagnosis to active movements like the recorded inputs. The first 41–50 records informed response modeling and 56 informed perturbations. All are development evidence.

Run `python -m scripts.continual.varied_response`. CPU 11.21 s including Node.
