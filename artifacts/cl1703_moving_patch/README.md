# CL1703 · Can each bounce use a different rising part of the face?

**Keeping landings within 50 mm of center left all four simulated arms short of sustained lift at .62.** Even the most favorable bound reached 97.81% of demand. Allowing the full 76 mm radius left one setup unresolved. Stop here for the interior case. The unresolved rim bound does not demonstrate any reachable movement.

[Protocol](PROTOCOL.md) · [Computation amendment](SCREEN.md) · [Model](../../scripts/continual/moving_patch.py) · [Analysis](../../scripts/continual/moving_patch_score.py) · [Data](results.json) · [Checks](../../tests/test_moving_patch.py)

[Kuhn's Octo-Bouncer](https://github.com/T-Kuhn/HighPrecisionStepperJuggler/blob/8ca4a995071af588c1553f9dd689ae9929528b8c/Unity/HighPrecisionStepperJuggler/Assets/HighPrecisionStepperJuggler/Scripts/ImageProcessingInstructionSender.cs#L160-L180) schedules 15 targets around a circle, with [descent and rise triggering different commands](https://github.com/T-Kuhn/HighPrecisionStepperJuggler/blob/8ca4a995071af588c1553f9dd689ae9929528b8c/Unity/HighPrecisionStepperJuggler/Assets/HighPrecisionStepperJuggler/Scripts/BallControlStrategyFactory.cs#L72-L107). That plate and 120 fps camera differ from the SO-101. The code supplies an idea and no evidence of extra lift. Here the ball may use a new point every impact, ideally following the side lifted by rotation. [CL1537](../cl1537_arrival_skill_lever/README.md) used a fixed longitudinal offset and stationary roll.

## Upper bounds on mean speed as a percentage of demand

For each of the first four [CL1521](../cl1521_preload_feedback/README.md) setups use the settled reference and maximize the bound over equal flights of 6–18 reads at 30 Hz and 22 native phases. Entries in parentheses are winning periods in reads. Window requires every sampled phase within a quarter read of a common phase, allowing even separate movements for each timing. Radius 50 mm leaves 26 mm to the edge.

| Setup | 50 mm | 50 mm window | 76 mm | 76 mm window |
|---|---:|---:|---:|---:|
| 151901 | 93.44 (14) | 92.62 (14) | 99.33 (13) | 98.33 (14) |
| 151910 | 84.25 (16) | 83.33 (17) | 89.25 (16) | 88.04 (17) |
| 151919 | 97.81 (13) | 96.27 (13) | 104.32 (12) | 102.42 (13) |
| 151928 | 78.35 (17) | 77.36 (17) | 83.05 (17) | 82.06 (17) |

The closest interior case, 151919 at 13 reads, needs 498.57 mm/s and permits at most 487.66. At the rim only eight phases at 12 reads and 17 at 13 remain unresolved on that setup. Lateral reach, tilt, spin and steering have no cost here. A margin above 100% can come from relaxing those requirements or even from the numerical geometry enclosing the disk.

## Why the bound includes longer patterns of changing commands

Use vertical flight with gravity 9.81 m/s² and one impact every T seconds. A contact height change h gives upward launch speed gT/2 + h/T and downward arrival speed gT/2 − h/T. Over any closed pattern of flights the h terms sum to zero. Using the same normal restitution e at each collision therefore requires average upward point speed of gT(1−e)/(2(1+e)). This includes different heights around the pattern. It need not hold on a short transient spending the initial drop energy.

Average commands at like phases across all flights. Position within 34 counts of both reference and activation, step ≤8 and step change ≤4 remain true by convexity, including transitions between flights. The linear pitch, roll and center-driven flex responses commute with this averaging. Use the [CL1532](../cl1532_arrival_skill_alternative/README.md) periodic response for pitch, [CL1277](../../scripts/continual/fast_impact.cpp) roll moving .65 toward the command after .21 read, and the center roll lever of about −5.82 mm/radian. Pan gives zero vertical speed in this approximation. Allow the full longitudinal lever for each pitch and full transverse lever for roll on a level surface. Count no additional flex at an offset.

The best point contribution is nonlinear in rates. First bound its magnitude from the command steps and impulse responses. To tighten competitive cases, enclose the disk in a square. At each encounter some corner maximizes the rotational speed. For each sign separately keep the fraction of flights and their conditional mean command history multiplied by that fraction. Impose scaled position, step and change constraints including ten previous pitch commands. Require consistency of overlapping histories and roll state on average across the boundary. Thus every periodic series has a feasible representation, but the converse can fail. A square separates pitch from roll. For remaining cases combine both in a circumscribed octagon with a separate group per vertex.

The initial conditional solver stopped on an excessive numerical gap after 61.46 CPU seconds. [The amendment](SCREEN.md) added the cheaper first bound. A second attempt stopped on a center gap after 5.66 s. Tightened solver tolerances gave a largest corrected dual gap below 1.2 × 10⁻¹³ m/s. Bound the residual against the variable box and add 10⁻⁸ m/s per program. These floating point checks are outside formal interval arithmetic. All 52 earlier fixed rim optima fit inside the bounds. Four different flights with overlapping histories reproduced independent motion calculations in tests.

The calculation leaves unequal flight durations, nonlinear poses, distributed blade motion and disturbances open. A useful next check on the one remaining arm would enforce actual lateral return and retained rim clearance. No active learner, hardware, settings, permission or controller changes.

## Reproduction

Verify hashes before regenerating in a copy without the output JSON. Final computation 20.45 CPU seconds excluding imports, seven tests 1.79 CPU seconds including imports. Approximately 93 seconds total including diagnostics and retries.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --check artifacts/cl1703_moving_patch/files.sha256
.venv/bin/python -m scripts.continual.moving_patch_score
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_moving_patch.py
```
