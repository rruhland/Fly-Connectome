# CL1913 · Which part of a rebound should carry over?

The camera often measured the first bounce well enough to detect a change in overall restitution. On CL1909 rehearsal, the current first low alone gave mean absolute coefficient error **.014** on 20 later offers. Reusing a learned speed dependence increased it to .075. On CL1902 with a genuinely speed-dependent ball the earlier estimates helped considerably, even before the new release. The approach does not reliably separate setup from material yet.

[History summary](summary.json) · [Replay](../../scripts/continual/rebound_curve_score.py) · [Analysis](../../scripts/continual/rebound_curve_report.py)

## What was learned

Use only delivered side-view ball and blade centers. Estimate the first rebound coefficient from incoming and outgoing trajectories relative to the visible blade speed. On a completed release, compare that contact with up to three later ones at least .3 m/s slower. Accumulate products of velocity and coefficient differences within the same release. Ridge regression with one coefficient gives the estimated change in response per unit slowing. No labels from the simulator. Estimate rebound at a standard 1 m/s. Carry the slope across offers and anchor the level to the most recent first hit. For the later estimate substitute the first usable new optical observation. The shorter prefix uses only frames received at that time. When missing, use the earlier forecast. No motion changed.

## Mean absolute error on 20 later offers per series

Compare against the known response at 1 m/s in the evaluator, .62 or .768 for CL1902 and .54 or .62 for CL1909. Last slope and first slope use one informative prior release. Flat uses only the new or most recent high-speed observation. The switched histories interleave the same paired CL1902 releases at slots three and five. Each CL1909 player has its own history on the same 24 initial conditions. These series are correlated.

| Series | Before, carried / latest / first | After first low, carried / latest / first | Flat, before / after |
|---|---:|---:|---:|
| Constant | .068 / .064 / .050 | .056 / .052 / .054 | .015 / .009 |
| Speed-dependent | .026 / .039 / .041 | .041 / .054 / .048 | .131 / .149 |
| Constant first then switch | .077 / .070 / .069 | .076 / .067 / .073 | .067 / .065 |
| Speed first then switch | .075 / .075 / .069 | .075 / .075 / .067 | .084 / .092 |
| CL1909 original | .093 / .080 / .087 | .070 / .066 / .054 | .045 / .014 |
| CL1909 recent | .086 / .074 / .092 | .067 / .065 / .059 | .045 / .014 |
| CL1909 rehearsal | .093 / .080 / .093 | .075 / .070 / .070 | .045 / .014 |

On the stable speed-dependent panel the advance over latest-only before release survived deletion of any one setup by at least .009. Before the first release the default .60 missed by .020 on constant and .168 on speed-dependent. Even after receiving the first low, those errors were .015 and .144. All 24 initial optical observations on both CL1902 conditions arrived before physical contact two, by a median 103 ms. CL1909 rehearsal had 22 of 24, median 97 ms. This timing comes from simulation. The data do not establish comparable lead on a physical arm.

The six-drop slopes on the constant CL1902 law were .102 / .087 / .065 / −.004 despite no true speed dependence. The matched alternative gave .140 / .119 / .110 / .104. A positive learned slope can reflect attachment, observation geometry or measurement error. With CL1909 rehearsal, carrying the slope gave errors .112 on the change and .098 on restoration before release, .076 and .106 after the first low. This is a reason to distinguish rapidly observed properties from earlier estimates whose validity depends on the body and cameras. No deployment recommendation.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/rebound_curve.py) · [Tests](../../tests/test_rebound_curve.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.rebound_curve_score
.venv/bin/python -m scripts.continual.rebound_curve_report
.venv/bin/python -m pytest -q tests/test_rebound_curve.py
```
