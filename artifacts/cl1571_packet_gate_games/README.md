# CL1571 · The fresh roster never reached a short history

[Protocol](PROTOCOL.md) · [Allocation](../tt2432_cl1571_roster/allocation.json) · [Player](../../scripts/continual/packet_gate_games.py) · [Scoring](../../scripts/continual/packet_gate_games_score.py) · [Results](results.json) · [Tests](../../tests/test_packet_gate_games.py)

**No opportunity to test the extra learner arose in these eight starts.** Both players returned 1, 3, 2, 2, 6, 1, 2 and 4 balls for a total of 21 and median two. The reactive opponent replied to every legal return. Both games on every start ended in arm fault. All 3,183 applied actions and their public observations matched. There were no first differences or downstream changes. Dropping the largest paired gain leaves zero.

The rolling gain still learned from 29 approaches. The ordinary read-four revision requires at most four consecutive inward packets at the cue. The shortest histories were five on 5736, 9094 and 8086. All three were terminal faults. The [frozen optical check](../cl1565_optical_uncertainty/README.md) had no effect. A separate implementation test reissued the same player code on 18 eligible historical CL488, CL523 and CL1558 prefixes. Six replacements and 12 retained strokes matched the archived native commands. None contribute to these scores.

Both arms used the CL488 direct bank and identical acquisition history at the beginning. Only the practice arm retained the extra 93-lesson consistency check, held fixed. Both kept their own ordinary ongoing rolling update. The roster was allocated once with eight fresh measured-release starts. No second roster. This is a null exposure, leaving the downstream benefit unresolved. [CL1574](../cl1574_packet_reply/README.md) asks a conditional question on four previously selected CL1102 opportunities using a different motor.

## Timing and verification

Arm command variation, measured velocity variation and joint path length per 100 intervals matched at 10.32, 56.23 and 4.48. Neither policy exceeded 16.67 ms by itself. The full camera and policy loop exceeded it on 660 rolling and 579 practice reads. Timing varied under host load. Native simulation used its own clock. Public actions were reissued and both trajectories replayed independently for all eight pairs. No qualification, latency guarantee or deployment.

The four play and replay processes recorded 241.05 CPU seconds after imports. Scoring recorded 3.24. Including process startup, allocation, tests, an affinity correction and a test fixture correction, the work used about 346 CPU seconds. The runner selects one CPU by slot index, so both CPU indices must be available.

Use the committed roster. To regenerate playing evidence use a disposable checkout without generated games, proofs or timing files. The one-time allocator was `scripts.continual.packet_gate_games_deck`.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
for n in 1 0 5 4
do
    taskset -c 2,3 .venv/bin/python -m scripts.continual.packet_gate_games "$n"
done
taskset -c 3 .venv/bin/python -m scripts.continual.packet_gate_games_score
taskset -c 3 .venv/bin/python -m pytest -q tests/test_packet_gate_games.py
```
