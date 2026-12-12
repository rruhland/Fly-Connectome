# Wrist-only rebound response under changed physics

[TT2120](summary.json) replayed the public wrist detections, encoders, references and commands on TT2060 X. The carried player saw all nine contacts as optical reversals. Its estimated upward speed at the third reversal was 0.885 m/s, compared with 1.443 after reset and 1.463 with the fixed table estimate. The moving blade speed estimates at the same reversals were 0.101, 0.127 and 0.072 m/s respectively. The third carried rise fell below the qualifying height. The next estimated blade speed reached 0.655 m/s and the rise was 251 mm. These values suggest sensitivity to vertical motion and contact timing. They do not isolate a causal effect of the estimated response.

[TT2121](../tt2121_wrist_impulse/summary.json) tested a different online update. At each detected reversal it used the ratio of outgoing and incoming ball speeds relative to the paddle, clipped the change and applied it to subsequent commands. It carried the scalar estimate between historical physics changes, starting with the wrist calibration and table response. This is a simulated wrist-only bounce sequence on the corrected assembly. It used no intermediate table games and added no bounce pretraining.

| Release | Original carry | Reset | Fixed table response | New update | New awards | New termination |
|---|---:|---:|---:|---:|---:|---|
| V | 14 | 14 | 15 | 4 | 5 | Drop at 124 commands |
| W | 14 | 14 | 15 | 14 | 14 | Capped at 270 |
| X | 2 | 6 | 9 | 3 | 12 | Capped at 270 |
| Y | 14 | 14 | 15 | 14 | 14 | Drop at 268 |

Scores count uninterrupted qualifying flights. X survived to cutoff with a gap at the fourth flight. Only two of four releases reached ten vs three for each prior treatment. Keep the original control and separate survival time from flight count. Native traces and all 932 public commands were checked. No real arm evidence.

Run `scripts.experimental.tt2120_wrist_response` without arguments, then `scripts.experimental.tt2121_wrist_impulse 0` with the repository's Python module runner in a clean copy. Tests are in [test_tt2090_depth_geometry.py](../../tests/test_tt2090_depth_geometry.py).
