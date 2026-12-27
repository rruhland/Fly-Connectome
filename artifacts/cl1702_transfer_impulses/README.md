# CL1702 · How much knowledge about an arm transfers between tasks?

**Earlier motion on the same simulated body improved prediction and preserved it on average through bounce practice. The bounce gain was concentrated in three cases.** Compared with the unchanged table prior, all four additional hits on first offers came from a single launch, 169328, on two response assignments. Only one hit of the total advantage remains when omitting that setup.

[Protocol](PROTOCOL.md) · [Code](../../scripts/continual/transfer_impulses.py) · [Histories and probes](results.json.gz) · [Preparation-only follow-up](../cl1704_ready_from_table/README.md)

Reissue 17 public CL641 table segments at small amplitude and 30 Hz across four setups as in [CL1636](../cl1636_joint_phase/README.md). Each setup gets its own even-index game. Predict encoder increments on nine separate segments from the adjacent games. Use the unchanged table-derived observer with eight taps per pitch joint. Accumulate the equations for the rounded increments and restore transient command history to rest at each boundary. Transfer the weights and covariance directly into the CL1680 motor. The mean-only control restores initial covariance. Frozen holds the incoming readout throughout, reset starts each offer with the transferred state. Its final error uses the last offer's posterior. The other-arm control changes the training response assignment according to CL1636.

Replay the same 24 CL1693 public image histories on eight arm assignments. Each model updates from its own movement. This is 192 paired mechanical trials with 32 first offers, not 192 independent camera releases. Count consecutive powers as in [CL1698](../cl1698_spin_options/README.md). The last columns show held-out table error in encoder counts per interval for the first 16 reads of each probe, averaged within setup and then over blocks.

| Initialization | First hits | Hits | ≥50 mm | Floor | Reached 1 / 2 | Rapid measured / issued | Table before / after |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prior | 24 | 139 | 130 | 135 | 105 / 34 | 81 / 78 | .891 / .487 |
| Transfer | 28 | 144 | 134 | 137 | 108 / 36 | 90 / 81 | .540 / .476 |
| Other arm | 17 | 131 | 118 | 115 | 100 / 31 | 74 / 82 | .972 / .489 |
| Mean only | 28 | 145 | 135 | 140 | 109 / 36 | 85 / 78 | .540 / .479 |
| Frozen | 28 | 143 | 132 | 131 | 105 / 38 | 93 / 81 | .540 / .540 |
| Reset | 28 | 142 | 132 | 132 | 105 / 37 | 98 / 76 | .540 / .506 |

Neither full nor mean-only transfer displaced a score against the prior. No triples. Five of the 32 transfer blocks had worse table error after bouncing despite the mean improvement. Frozen uses a snapshot copy discarded after each offer. The active input has zero coefficient for the changing innovation during snapshot. The test checks that property.

### Removing the choice of rhythm

The independent [CL1700](../cl1700_learned_lift_capacity/README.md) diagnostic teacher used only the entry estimate. At the same period chosen by the transferred model, nonlinear quiet speeds reached 30.3% of the .62 requirement for transfer, 13.4% prior, −4.8% other. Minimum over quiet and both disturbance directions gave 25.7%, 8.5%, −9.9%. Negative means downward at some time in the required window. Gains survived every one-family omission along with improved pre-bounce table prediction.

Keep the mechanical transfer evidence. Increased turns and limited launch diversity preclude advancing this approach. No active table award, new camera feedback, hardware or new skill from scratch was tested. It takes prior bounce practice and small command reissues on the new simulated arm. About 16.78 CPU seconds.

### Reproduce

Use a separate checkout with this study's outputs absent and Markdown retained. Keep the input studies intact. From the repository root with the existing Python, OpenCV, C++, EGL and Node environment, run

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.transfer_impulses
.venv/bin/python -m pytest -q tests/test_spin_options.py
```
