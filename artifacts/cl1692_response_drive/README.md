# CL1692 · Learn to act on relative shoulder and elbow response

**Six additional third lifts in practice. No extra repeat on fresh launches in [CL1693](../cl1693_response_trial/README.md).** The additional response correction passed the practice screen, with a substantial increase in rapid command reversals.

[Design](PROTOCOL.md) · [Fit](../../scripts/continual/response_drive.py) · [Signed](signed.json) · [Magnitude](size.json) · [Practice](screen.json.gz) · [Motion](motion.json)

Read each joint's rapid response as the sum of its first three learned impulse coefficients. Subtract the prior shoulder minus elbow difference from the observed difference. Divide by .45 and clip to ±1. At activation store this estimate and use its two signed parts to weight smooth contributions to pitch rate. The comparison learns from magnitude alone. The original rate motor continues to update and use encoders every read. Add the contribution only after a public revision above .71 and at forecast time zero or later. At the start of a new setup the additional term is zero.

Treat all 96 releases in CL1652, CL1668, CL1680 and CL1684 as practice. Exchange full shoulder and elbow response curves including long gain to make a second arm. Replay CL1680 to supply incoming response estimates. There were 76 eligible nonzero cases across the arms. Compare 80 antithetic samples plus the zero, best and center parameters over 12 rounds. Use 65% mean and 35% worst advantage over three free-flight timings, including costs of measured reversals and travel. No gradients. Score each actor's own chronological movements under fixed recorded cameras and expiry. Unchanged CL1680 and CL1684 commands are checked on their original films.

| Readout | Hits | ≥50 mm | Timing floor | Reached 1 / 2 / 3 | Rapid measured / issued |
|---|---:|---:|---:|---:|---:|
| Erase extra term | 118 | 112 | 109 | 87 / 28 / 3 | 48 / 49 |
| Signed | 124 | 118 | 111 | 87 / 28 / 9 | 39 / 78 |
| Magnitude | 121 | 114 | 112 | 87 / 27 / 7 | 44 / 50 |
| Sign reversed | 119 | 113 | 111 | 87 / 27 / 5 | 61 / 69 |
| Fixed prior | 113 | 110 | 105 | 82 / 29 / 2 | 40 / 60 |
| Reset each offer | 113 | 110 | 109 | 83 / 27 / 3 | 52 / 61 |
| Activation snapshot | 118 | 113 | 109 | 85 / 27 / 6 | 40 / 76 |

Count consecutive powers from contact two before expiry, speed >50 mm/s and rise ≥45 mm. The floor sums per-drop minima over −10, zero and +10 ms. Signed improved the four panel totals from 23 / 35 / 31 / 29 to 23 / 36 / 33 / 32, with six gains and zero losses. Both earned 20 hits on initial offers and 42 on weak rebounds. Compare against erasure to isolate the additional term. The original still learns with that term removed.

### Measurement alignment

Encoders are read before writing the command. [Recount](../../scripts/continual/response_drive_motion.py) stores three pitch counts per row. The original screen counted measured reversals from start−1 through stop−1, the second uses start through stop where available, and the third uses issued targets including their previous value. Use the latter two here and the corrected measured totals in CL1688 and CL1689. Signed measured rises from 38 to 39 on correction. This leaves both the practice decision and the command jitter concern intact. The first screen check assumed matching original contact data on all panels. Only the CL1680 and CL1684 records have that reference for this actor. All panels were scored. About 102.76 CPU seconds for saved fits, screen and recount.

### Reproduce

Use a separate checkout with this study's outputs absent and Markdown retained. Keep the input studies intact. From the repository root with the existing Python, OpenCV, C++, EGL and Node environment, run

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.response_drive signed
.venv/bin/python -m scripts.continual.response_drive size
.venv/bin/python -m scripts.continual.response_drive_screen
.venv/bin/python -m scripts.continual.response_drive_motion
.venv/bin/python -m pytest -q tests/test_branch_rates.py
```
