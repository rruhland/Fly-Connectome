# CL1186 · Better online grip estimates, unchanged bounce count

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/grip_pose_play.py) · [Verification](../../scripts/continual/grip_pose_play_score.py) · [Results](results.json) · [Tests](../../tests/test_mixed_install.py)

Apply [CL1185](../cl1185_pose_attribution/README.md) in closed loop on the four [CL1184](../cl1184_mixed_install/README.md) installations. Store the measured pose adjustment after each completed flight and before updating grip memory. Also reverse its sign. Every first offer exactly matched the original through the final movements and detections. Reconstruct each pose by sample index and each forecast from the unaltered optical labels, then replay the full session.

| Grip memory | Later error ° | Error on remount / restoration ° | Tilt at release ° across all offers | Hits | Powered second / pair / triple |
|---|---:|---:|---:|---:|---:|
| Command | .680 | .571 / .713 | .925 | 25 | 20 / 4 / 1 |
| Measured | .340 | .337 / .233 | .827 | 25 | 20 / 4 / 1 |
| Reversed | 1.063 | .813 / .975 | 1.081 | 24 | 19 / 4 / 1 |
| Initial plus relative wrist | .583 | .566 / .568 | .932 | 24 | 19 / 4 / 1 |

On all 32 offers including the common first estimate, mean mount error fell .670° to .373°. Across eight switches, measured reduced release tilt from .920° to .781° while keeping six hits. All four histories tied command on hits, preserving previously powered seconds, pairs and triples. Rapid measured turns increased from 2.30 to 2.52/s in matched windows and jerk per speed increased from 723 to 730. Rapid turns exceeded the allowance vs both reversed and initial plus wrist. The extra hit vs each came from one setup. Two missed starts, no sustained preparation flags, no active holds, median one, best three. The eight weakest drops earned nothing. Keep the estimator for diagnosis. No player qualifies.

Run `python -m scripts.continual.native_batch grip_pose_play 0 1 2 3` and `python -m scripts.continual.grip_pose_play_score`. Python CPU 319.58 seconds generation and 88.08 verification.
