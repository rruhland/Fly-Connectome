# CL1488 · Independent physical replay of the sixteen simulated openings

[Replay code](../../scripts/continual/ready_normal_replay.py) · [Evidence and 23 input hashes](replay.json) · [Tests](../../tests/test_ready_normal_replay.py) · [Study protocol](PROTOCOL.md)

**All 16 openings reproduced from launch.** The regenerated public ball packets and encoder angles matched exactly on all 2,079 reads, including 178 reads with no ball packet. All 200 native events matched, including the learner's 16 contacts. The independent referee counted one legal reply per opening after excluding each service. All 16 landing sides matched.

| Mount pitch | Control reads | Available packets | Native events | Replies | Negative x / nonnegative x |
|---|---:|---:|---:|---:|---:|
| −1.50° | 495 | 445 | 49 | 4 | 3 / 1 |
| +4.25° | 539 | 495 | 51 | 4 | 3 / 1 |
| +2.25° | 532 | 490 | 49 | 4 | 1 / 3 |
| −3.75° | 513 | 471 | 51 | 4 | 3 / 1 |

The replay reads the first sixteen [CL909 starts](../tt2427_cl909_roster/allocation.json) independently in order. Each set of four uses a newly built court with the original CL373 fixture. The compiled racket quaternion must give the expected local normal for the stated pitch, the blade center must stay fixed, and the principal inertias and inertia frame must agree with the saved settings.

For each launch, reset the original opponent and send the six archived action channels directly to the native simulator. Rebuild the camera observer and check each delivered packet against the stored observation. The learner never chooses an action in this replay. Check the physically applied reference against the stored reference on every read, with maximum discrepancy 2.45 × 10⁻¹⁴ rad or less. Check the current and previous encoder readings and physical reference against the cut at the cue. Recompute the ordered event digest from the simulator and the score through the independent TT462 referee. The replay ends at the first earned reply. Only the initial award was a service. Negative x and nonnegative x define the two landing bins.

This checks consistency of the trajectory, sensor outputs and immediate scoring under the original physics, optics and opponent implementations. It does not independently validate the optics against hardware, compare rendered pixels, test new starts or establish a sustained streak or transfer gain.

## Reproduction

Use the study environment with native rendering and one available CPU. With the saved evidence present, the replay compares every recorded field except elapsed CPU time. The tests verify the stored action, event and packet hashes and reject an incorrect pitch sign without invoking a simulator.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.ready_normal_replay
.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_ready_normal_replay.py
```

Replay 70.10 CPU seconds including completed child work through scoring, 71.92 CPU seconds including shutdown. Two tests passed.
