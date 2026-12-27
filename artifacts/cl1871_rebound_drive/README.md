# CL1871 · Can joints take turns recovering?

**Changing which joints recover together altered the issued motion on 41 of 48 later drops. It changed zero nominal powered scores compared with removing the alternating term.** Each fit earned 70 powered lifts compared with 73 from landing. Stop before responsive evaluation.

## Control and practice

Begin with [CL1774](../cl1774_landing_play/README.md) direct increments. From the first revised optical request add a learned rate change to each pitch joint. Keep short flights, even below the ordinary CL1818 entry threshold. Use phase from estimated incoming speed and remaining time and restrict updates to 1/12–1/8 of a cycle per exchange. In addition to the common sine and cosine terms and their products with period, two features differentiate elbow from shoulder and wrist with zero mean. These features repeat over two flights for the alternating candidate, one for the matched comparison. Learn the magnitude and direction from practice. Feedback terms include displacement, prior rate, body estimate, encoder discrepancy and measured change. No simulated contact label enters the player.

The [cached starting states](bank.json.gz) came from [replaying](../../scripts/continual/rebound_drive_setup.py) all 96 [CL1869](../cl1869_cycle_entry/README.md) landing films. Check commands, pitch trajectories, contacts, 45 and 50 mm counts on all 13 timing shifts. Keep this cache on the evaluator side. Building it took 139.30 CPU s. Using it to replay and grade six alternatives on 48 releases took 5.08 s.

Use only the 48 original films for [practice](../../scripts/continual/rebound_drive_fit.py), 46 with active revisions. Each [fit](fit.json.gz) used 26 generations, 16 paired perturbations per generation and the same random draws. Use CL1812 award differences over nominal and ±10 ms, movement and command jerk costs, and a product of soft height and speed margins for each successive hit. Prior camera data stay fixed when commands change. Both fits kept 77 nominal powers and improved three-shift minima from 71 to 74. Measured rapid pitch turns fell from 42 to 25 alternating and 17 single period, but summed visible pitch travel after cutoff increased from 29.97° to 38.96° and 38.61°. Both fits together used 52.80 CPU s.

## Later movements

[Evaluate](../../scripts/continual/rebound_drive_score.py) on 24 varied and 24 changing releases with their own responsive mechanical models and rounded encoders. Keep pan, roll, camera history, timing and expiry from the landing film. The matched observation period is therefore the original landing duration for every player. It can exceed [CL1870's](../cl1870_flight_value/README.md) common window over separately observed trajectories. Measure speed, jerk per speed and rapid turns across five axes. Tail is mean measured travel for 28 complete 500 ms follow-ups.

| Response | Varied / changing | 45 / 50 floors | Reached 1 / 2 / 3 | Rapid measured / issued | Speed °/s | Jerk per speed | Tail ° |
|---|---|---|---|---|---:|---:|---:|
| Landing | 34 / 39 | 70 / 70 | 40 / 22 / 11 | 36 / 40 | 19.22 | 487 | .447 |
| Alternating | 32 / 38 | 66 / 66 | 40 / 20 / 10 | 57 / 43 | 19.04 | 487 | .876 |
| Single period | 32 / 38 | 67 / 67 | 40 / 20 / 10 | 55 / 55 | 19.17 | 481 | .737 |
| Alternation removed | 32 / 38 | 68 / 68 | 40 / 20 / 10 | 59 / 47 | 19.08 | 487 | .796 |
| First interval only | 32 / 38 | 67 / 67 | 40 / 20 / 10 | 51 / 42 | 19.06 | 488 | .910 |
| Arm frozen after Ready | 32 / 41 | 63 / 63 | 40 / 22 / 11 | 57 / 42 | 18.95 | 485 | .862 |

Every median was one across the 48 releases. No one reached four or eight. Alternation gained one and lost four vs landing. The frozen comparison changes arm updating throughout the entire movement, including the opening. The higher changing count with frozen estimates lost timing robustness. The observed shift in travel and rapid turns rules out using these weights on the arm.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/rebound_drive.py) · [Tests](../../tests/test_rebound_drive.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.rebound_drive_setup
.venv/bin/python -m scripts.continual.rebound_drive_fit
.venv/bin/python -m scripts.continual.rebound_drive_score
.venv/bin/python -m pytest -q tests/test_rebound_drive.py
```
