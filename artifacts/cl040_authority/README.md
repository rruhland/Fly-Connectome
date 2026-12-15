# CL040 · The same reference raised the simulated target and lowered the blade

[Plan](PROTOCOL.md) · [Simulation](../../scripts/continual/authority.py) · [Audit](../../scripts/continual/authority_score.py) · [Results](results.json)

**The reversal survives a common clock.** Compare a shoulder-led lift and a version shifting the requested shoulder change to the elbow. Keep the wrist adjustment and the timing. Use the last full command two ticks before the optical contact forecast, capped at 30. Every approach had a reading before first contact in all three trials. The optical arm model converts the reference and the encoder position into two estimates of height. Both are relative to the original movement at the same time on the same approach.

| Original stroke | N | Shoulder reference | Shoulder achieved | Elbow reference | Elbow achieved |
|---|---:|---:|---:|---:|---:|
| Rapid miss | 16 | +51 mm | −73 mm | +32 mm | +23 mm |
| Rapid contact | 11 | +51 mm | +3 mm | +28 mm | +26 mm |
| TT2052 miss | 12 | +57 mm | +48 mm | +32 mm | +21 mm |
| TT2052 contact | 71 | +57 mm | +28 mm | +32 mm | +30 mm |

Values are group medians. On the 16 misses, the median change to the issued shoulder reference was +0.302 radians, matching the intended increment. The median change to the measured shoulder angle was just +0.025. The wrist moved −0.358 for a requested −0.335. Only one blade rose. For the elbow variant 12 rose. The reference reached its target, but different joints followed the change unequally. Identifying particular physical causes such as torque limits would require further intervention. These are simulated joint readings with a learned optical body model. Neither the miss flag nor the second trajectory is available to a player before acting.

| Higher arrivals | Original legal / paired | Shoulder | Elbow |
|---|---:|---:|---:|
| Rapid 27 | 8 / 8 | 6 / 6 | 8 / 6 |
| TT2052 83 | 46 / 35 | 44 / 34 | 54 / 36 |

Elbow won two additional paired rapid returns and displaced four. Just one addition was beyond the coordinated CL039 bank. Stop this intervention. CL040 reproduced the first two movements' legal awards and approach measurements and reused their ±1 mm checks. It ran new sensitivity checks on all elbow wins. There were 454 native evaluations in 24.49 CPU seconds. An initial capture used 21.82 seconds. Repeating the run to also save initial observations and planned commands reproduced every original array exactly.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# Optional native regeneration
# .venv/bin/python -m scripts.continual.authority
.venv/bin/python -m scripts.continual.authority_score
.venv/bin/python -m pytest -q tests/test_authority.py
```
