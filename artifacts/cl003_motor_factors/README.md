# CL003 · Movement size changed retention most

[Protocol](PROTOCOL.md) · [Simulation and scoring](../../scripts/continual/motor_factors.py) · [Public joint tapes](readings.npz) · [Per-sequence scores](results.json)

In 256 MuJoCo simulations, the same five-axis direction changes were repeated at two command sizes, two starting postures, two actuator gains, two delays and two racket masses. The compact TT20 camera assembly and TT1064 paddle were attached throughout. The ball stayed clear. Each sequence independently adapted the [CL002](../cl002_transfer_confidence/README.md) table predictor for 60 commands. We then measured errors on the same 19 rapid table movement contrasts without restoring any weights. The frozen model's error was 11.979 mrad.

| Factor changed with all others matched | Change in table error after practice, mrad |
|---|---:|
| Command magnitude 0.08 → 0.65 | −34.032 |
| Bounce → table posture | −0.020 |
| Servo gain 1.0 → 0.70 | +0.868 |
| Added delay 0 → 8.33 ms | −1.923 |
| Paddle mass and inertia 1.0 → 1.4 | −0.115 |

Each value is the second level minus the first, averaged over matched cells within each seed then over eight seeds. Negative here means less interference on return to the table. It says nothing by itself about whether a delayed arm plays better. The command-size effect ranged from −35.26 to −32.46 across seeds and remained dominant after removing each seed. The largest interaction with size was the gain change (−1.77 mrad).

| Nominal servo, delay and load | Small movements | Large movements |
|---|---:|---:|
| Bounce posture, table revisit | 49.41 | 16.16 |
| Table posture, table revisit | 48.82 | 16.52 |
| Bounce posture, last 55 one-step predictions, local / frozen | 2.13 / 6.17 | 7.38 / 8.26 |
| Table posture, last 55 one-step predictions, local / frozen | 1.88 / 6.20 | 7.47 / 8.60 |

Learning small movements genuinely improved local prediction while damaging large-action prediction. The full-range source model was also worse than cold on early small movements at nominal settings. Movement size alone can produce this interference in a two-coefficient linear model. The experiment cannot separate nonlinear actuation from estimator bias or attribute every CL002 error to this mechanism. No camera observations, real hardware, game wins or trained action policies were evaluated. Test a magnitude-dependent response on different, natural motion histories next.

From repository root, regenerate recordings or just run analysis on the committed file.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
python -m scripts.continual.motor_factors capture
python -m scripts.continual.motor_factors analyze
python -m pytest -q tests/test_motor_factors.py
```
