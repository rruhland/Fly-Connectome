# CL1185 · How much of the apparent mounting error came from joint movement?

[Protocol](PROTOCOL.md) · [Memory](../../scripts/continual/pose_attribution.py) · [Replay](../../scripts/continual/pose_attribution_score.py) · [Results](results.json) · [Tests](../../tests/test_mixed_install.py)

**Subtract the estimated pose during the incoming ball's approach when saving the optical lesson.** A grip estimate based on the commanded preparation endpoint absorbs any error between that reference and the moving arm. Use the last first-contact forecast before the optical departure, then interpolate the three encoder angles at that time after play. Keep the previous rule if timing is unavailable. Usable lessons include failures. Missing labels leave a slot empty. No actual impact time or mount identity goes into retrieval.

Replay the original histories, forecasting before each new release. Retrieve the nearest compatible wrist appearance and apply the existing [relative angle model](../cl982_grip_pivot/README.md). The original estimates and sources reproduce exactly. These are mean absolute errors in degrees on 28 later offers per row. Repeated camera and installation conditions prevent treating these as independent trials.

| Saved movement | Initial plus relative wrist | Nearest using command | Nearest using encoders | Reversed correction |
|---|---:|---:|---:|---:|
| CL1175 wide | 2.450 | .522 | .427 | .770 |
| CL1178 wide | 2.427 | .684 | .535 | .976 |
| CL1178 drive | 2.416 | .918 | .724 | 1.325 |
| CL1183 range | .649 | .972 | .463 | 1.574 |
| CL1183 passive | .662 | .699 | .452 | 1.071 |
| CL1184 full | .577 | .680 | .337 | 1.108 |

On CL1184, errors fell from .571 to .341° on the first remount and .713 to .241° on restoration. Removing the most favorable installation left .275° improvement over command and just .023° over initial plus wrist. All 30 usable lessons had an available forecast. On the five powered first contacts with labels from range, label error fell from 1.02° to .36°. Small sample. Pooling compatible examples and averaging the nearest with the initial estimate each failed at least one cross-history check. [CL1186](../cl1186_grip_pose_play/README.md) tests the selected rule in play.

Run `python -m scripts.continual.pose_attribution_score`. Python CPU 4.07 seconds.
