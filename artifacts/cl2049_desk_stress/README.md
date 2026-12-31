# Free releases in eight plausible interpretations of the recorded desk

**Practice helped. Updating after each drop failed the comparison.** Using two streams of simulated 640 × 480 MJPG exposures on the nominal actuator, [CL2039](../cl2039_response_rate/README.md) raised powered pairs from three to eight. Against the corresponding frozen learner it lost one pair. Unsupported travel more than doubled compared with the earlier [CL1992](../cl1992_edge_return/README.md) motor. The direction of the learning effect varied with the unmeasured response to a positive first movement.

Each entry counts openings / pairs / triples per 64 offers. A powered run starts at physical impact two. Each counted impact requires upward blade speed over 50 mm/s and simultaneous ball rise and clearance of at least 45 mm before expiry. Include all ten waits. All 54 activations started before contact. No run reached four.

| Camera and actuator | CL1992 updating | CL2039 updating | CL2039 frozen | CL2039 after one lesson |
|---|---:|---:|---:|---:|
| Projected nominal | 26 / 2 / 0 | 36 / 7 / 0 | 36 / 10 / 0 | 34 / 9 / 1 |
| Projected earlier | 17 / 1 / 0 | 29 / 7 / 0 | 31 / 6 / 0 | 29 / 9 / 0 |
| Projected later | 33 / 4 / 0 | 36 / 11 / 2 | 35 / 8 / 1 | 34 / 11 / 0 |
| MJPG nominal | 25 / 3 / 0 | 35 / 8 / 0 | 36 / 9 / 0 | 37 / 7 / 1 |

With MJPG, the updating CL2039 player opened on eight of eight first offerings vs three for updating CL1992. None of those first ones made a pair. On later drops the improved motor earned 27 openings and eight pairs vs 22 and three. The five additional pairs were concentrated in three setups and displaced none. At 50 mm it had five pairs vs one for CL1992 and eight frozen, at 25 mm it had 16 vs seven and 14. The comparison of online versus frozen is sharper than the gain from practice. In 46 cases an issued command and later rounded joint reading differed. In 45 the measured difference preceded the second impact on the frozen trajectory. Joints changed early enough to matter yet no run improved and two worsened.

Under the MJPG comparison, mean measured rapid turns per second rose from 1.83 to 3.55 and jerk per speed from 323 to 372. Travel over 500 ms from the end of active control rose 4.08→9.32 counts per offer. Frozen CL2039 traveled 11.81. Median first activation was .3 ms before the reconstructed historical instant, conditional on activation. Its median lead to the initial contact was 43 ms and the paddle was moving down at a median 25 mm/s. The second contact, when observed before expiry, was 272 ms after activation, with median upward movement of 246 mm/s.

## Limits

These are **eight familiar drops reused across eight models** from [CL2048](../cl2048_desk_fit/README.md). The other camera and actuator versions are paired stresses. The old arm starts and three optical marks near the blade set up the simulated releases. They do not supply real new behavior or a unique calibration. The laws and actuator responses are guesses. The paired research cue can activate on supported motion. No hardware authorization.

[Reissue](../../scripts/continual/desk_stress49_reissue.py) used the current sensor readings, carried state and generated receipts, reproducing all 61,440 control reads. The compressed logs store numeric detections. The full images are generated afresh. [Scoring](../../scripts/continual/desk_stress49_score.py) rechecks simultaneous clearance and splits first exposure from later ones. Saved run cost 801.62 CPU seconds including verification. An early reissue read reached the final MJPG run before it was written. The four verification files were regenerated after completion with explicit gzip suffixes.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/desk_stress49.py) · [Tests](../../tests/test_desk_stress49.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.desk_stress49 proxy-same proxy-early proxy-late
taskset -c 0 .venv/bin/python -m scripts.continual.desk_stress49 mjpg-same
taskset -c 0 .venv/bin/python -m scripts.continual.desk_stress49_reissue
taskset -c 0 .venv/bin/python -m scripts.continual.desk_stress49_score
.venv/bin/python -m pytest -q tests/test_desk_stress49.py
```
