# CL2099 · A few milliseconds matter at the second upward return

**An offline teacher found two powered returns on 13 of 64 offers with shared tilt. A one-read delay kept three.** The current direct learner had one. The harder half of the test failed the [practice gate](PRACTICE.md). Even given exact simulated conditions the teacher found only two pairs on 32 constant-response drops. Treat this as evidence of limited timing margin.

Every response uses the same [desk reconstructions](../cl2090_measured_posture/README.md) and the corresponding historical neutral command, start and expiry. Each half reinterprets the same eight releases four ways. Eleven waits included in each 64-offer response. Contact one earns zero. Require >.05 m/s upward paddle speed and 45 mm simultaneous rise and clearance on physical contact two and each subsequent contact. The teacher can see the future and the exact dynamics. It gets 1,344 rate histories per active release, seeded by the earlier command. No number here represents a new policy's score. Search failure does not imply physical impossibility.

| Dynamics and control | One | Two | Three | Four | Pairs, 50 mm | Pairs, 25 mm |
|---|---:|---:|---:|---:|---:|---:|
| Original blade, learner | 41 | 11 | 3 | 0 | 10 | 19 |
| Original blade, teacher | 45 | 21 | 12 | 4 | 20 | 33 |
| Shared tilt, learner | 39 | 1 | 0 | 0 | 1 | 12 |
| Shared tilt, teacher | 45 | 13 | 0 | 0 | 9 | 27 |
| Shared tilt, teacher with +5 ms delay | 41 | 9 | 0 | 0 | 6 | 23 |
| Shared tilt, teacher one sample later | 35 | 3 | 0 | 0 | 2 | 10 |
| Shared tilt with doubled reversal allowance in simulation | 52 | 27 | 11 | 0 | 26 | 43 |

* Original blade at standard limits gave one pair under constant restitution and 20 under speed-dependent restitution. Shared tilt gave two and 11. Only one of the former and eight of the latter survived the extra 5 ms. All earlier openings survived in both nominal teacher comparisons.
* The simulation-only stress permits changing rate by eight counts per cycle instead of four, with the same maximum rate of eight counts, travel of ±34 and 30 Hz reads. It gave seven and 20 pairs by response family, six and 20 at the extra 5 ms. This is a control for the importance of reversal timing, with no change to any real settings.
* Simulated measured RMS speed, normalized jerk, rapid reversal rate and travel during the first half second of hold were .160 / 471 / 4.45 / 7.08 for the shared learner, .156 / 464 / 2.95 / 6.26 for its nominal teacher, .199 / 472 / 4.69 / 7.68 for the stress teacher. Distances in encoder counts. Limits apply during active movement. At the switch to hold an abrupt rate change above four occurred on 16 prior and 19 nominal shared teacher attempts. A deployable motor also has to manage the end of movement.
* Verified all teacher outputs against the original dense physics, scoring and independent reruns from Ready. Late controls use unchanged historical expiry. They isolate timing only. The experiment has no hardware, regenerated cameras, learning or safety claim. 68.03 production CPU seconds. A promising different intervention would increase the time available to brake and reverse or reduce tool deflection without faster issued changes.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/impact_window99.py) · [Tests](../../tests/test_impact_window99.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.impact_window99 shared coupled
taskset -c 0 .venv/bin/python -m scripts.continual.impact_window99 stress
taskset -c 0 .venv/bin/python -m scripts.continual.impact_window99_score
.venv/bin/python -m pytest -q tests/test_impact_window99.py
```
