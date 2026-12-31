# CL2064 · Optical response estimates changed motion but cost powered returns

**Reject both trained residuals for play.** On 192 releases with known synthetic tool responses, prior public measurements selected the correct prototype on all 165 subsequent offers with usable history. The conditional motor produced 43 powered pairs, compared with 59 for the original updating CL2039 motor and 48 for an equally practiced general motor. The clearest gain was less measured motion. Mean travel during the 500 ms after expiry fell from 8.93 to 2.65 counts and rapid turns fell from 5.35 to 2.68 per second.

[Protocol](PROTOCOL.md) · [Fit commitment](FIT.md) · [All comparisons](summary.json)

## Transfer

Each entry gives openings / pairs / triples / four consecutive returns on 192 offers including waits. A run begins on the second physical impact. Each return requires upward speed above 50 mm/s and both vertical rise and separation from the moving paddle of at least 45 mm at the same instant through expiry. Columns for 50 mm report pairs. These are responsive projected camera simulations, with no physical qualification. Both panels share launches and signed actuator shifts. The second panel moves both modes 25% toward a second prototype, creating responses outside the fitted library.

| Policy and prior history | Prototype tools | 50 mm | Interpolated tools | 50 mm |
|---|---:|---:|---:|---:|
| Frozen | 106 / 56 / 17 / 3 | 51 | 103 / 53 / 17 / 3 | 51 |
| Updating CL2039 | 108 / 59 / 16 / 4 | 51 | 107 / 57 / 16 / 3 | 48 |
| Autonomous conditional | 101 / 43 / 10 / 1 | 31 | 102 / 51 / 8 / 1 | 37 |
| Autonomous general | 101 / 48 / 6 / 0 | 35 | 101 / 47 / 5 / 0 | 31 |
| Shared conditional | 100 / 41 / 8 / 1 | 32 | 100 / 52 / 9 / 1 | 37 |
| Shared general | 101 / 48 / 5 / 0 | 35 | 100 / 48 / 6 / 0 | 30 |
| Shared uniform | 100 / 50 / 9 / 0 | 35 | 100 / 47 / 9 / 0 | 33 |
| Shared first only | 100 / 41 / 8 / 1 | 32 | 100 / 52 / 9 / 1 | 37 |
| Shared wrong | 102 / 46 / 6 / 1 | 35 | 101 / 38 / 6 / 1 | 28 |

The fully frozen control uses initial ordinary weights and no optical update. CL2039 updates ordinary feedback. Autonomous general and conditional roles gather independent histories from their own earlier movements. The five remaining controls share exactly the earlier CL2039 ordinary memory and its prior side marks. Pooled general uses the availability of that history. Uniform uses the mean of the four learned maps after history is available. Wrong rotates their inferred weights by two positions. First freezes only the optical interpretation at its first usable movement. No optical history leaves the acquired CL2039 bias unchanged. Complete records include every prior, applied correction, accepted trajectory and grade.

* **Optical specificity failed.** On known responses the shared conditional motor gained six pairs over the general and displaced 13, falling to a net loss of ten with its best room removed. Against wrong it gained eight and lost 13. Continuing to update the optical estimate beyond the first usable history changed a single issued trajectory and no grade. The autonomous conditional gained six pairs and lost eleven against the autonomous general, gaining five and displacing one triple.
* **Interpolation changed the comparison.** Across 165 offers with prior evidence the autonomous interpretation selected the larger contributing prototype 136 times. The shared conditional motor gained nine pairs and displaced five versus pooled general. Against wrong it gained 18 and displaced four. Continuing optical updates changed 19 trajectories from first-only with identical streaks. Autonomous conditional achieved 51 pairs vs 47 general and 57 CL2039. Across 149 shared third encounters its mean lift again fell relative to CL2039, from 79.6 to 65.4 mm/s, and simultaneous clearance fell from 35.7 to 32.8 mm. The gains over controls did not repeat across the two panels.

## Where the losses occur

* **Changed before contact.** In 147 known-tool comparisons with CL2039, both the command and rounded joints changed before impact two. The median lag to different readings was one read. On room 1 offer 2, read six changed pitch references from [−12, 12, 10] to [−12, 12, 4]. At read seven the measured pitch changed from [0, 3, 4] to [0, 3, 2] and that run improved from two to three. Across all offers only four runs improved, 35 shortened. There were 171 activations. All initial outcomes matched across roles.
* **Exposure.** With no usable prior both autonomous conditional and CL2039 produced seven pairs in 27 offers. With one prior activation they got eight and ten, then 28 and 42 in the remaining 138 offers. Across offers 2–4, 5–6 with the changed installation, and 7–8 with the original view restored, pairs were 18 vs 25, 8 vs 13 and 11 vs 15. All weak and dissipative setups gave zero pairs for both motors. Lively gave 17 vs 27 and nonlinear gave 26 vs 32.
* **Clearance.** The autonomous conditional gained two pairs and displaced 18 against CL2039. Twelve displaced pairs were interrupted by third-impact clearance alone, three failed both speed and clearance there, one failed third lift, one missed the third encounter, and one failed second lift. Counting absolute rise alone gives 59 vs 68 pairs. On 171 shared second encounters lift rose 218 to 237 mm/s while simultaneous height fell 58.8 to 56.4 mm. On 149 shared thirds the time advanced from 660 to 654 ms, speed fell 90 to 76 mm/s and simultaneous height fell 36.0 to 32.6 mm. On 115 shared fourths the same measurements were 806 to 797 ms, 67 to 39 mm/s and 19.5 to 17.1 mm. These are selected surviving flights.
* **Motion.** Jerk divided by speed fell from 379 to 323 per second squared and mean angular RMS speed fell from .153 to .137 rad/s. In 137 windows matched within 10% measured early speed and 16.7 ms second-impact time, early turns fell from 8.69 to 6.57 per second and held travel from 10.62 to 3.58 counts. Pairs fell from 53 to 40. The original acquired motor after ordinary updates still had the most pairs on known tools. These quantities do not establish comfort or safety.

## Practice and verification

Start from the [CL2039](../cl2039_response_rate/README.md) unconditional direct bias. Add 18 coefficients using current gap, speed, displacement, measured increment and reference error. Mix the specialized maps only from earlier [CL2061](../cl2061_flex_read/README.md) side mark and pitch histories. There is no exposure to simulator time, contact markers or future motion in the added feedback. Each training room contributed an initial ordinary activation opportunity under each of two tool assumptions, on the same sign-uncertain actuator. Of 192 offers, 182 activated and provided optical evidence. The ordinary public rule produced 179 usable readings. All 182 usable optical histories selected the correct prototype. Of 96 setup pairs, 91 supplied both measurements, yielding 728 paired launch choices. Candidate comparisons use the same launches, empirical CL2050 exposure schedule and held continuation. Both fits evaluated 64,512 drops, including references, on the same 3,584 draws covering 1,350 unique launches. The conditional map has four times the parameters and apportions credit across heads. Equal budget does not equalize evidence per head.

Each transfer role retains all offers. Identical movement inputs on a given release reuse a single verified rollout. Reissue checks cover the full simulation with its held continuation. No test trajectories update the fitted parameters. The separate comparison of shared histories identifies the effect of interpretation on one movement. It does not establish an independent online gain.

The retained runs used 322.92 process seconds in total. Calibration and pilot used 15.23, conditional and general searches used 65.10 and 61.47, and 2,862 distinct transfer trajectories used 181.12. Totals exclude reporting, tests and an initial partial batch repeated after normalizing a tuple versus JSON list equality check. The repeated batch was identical after JSON encoding.

## Reproduction

From the repository root, the commands below verify recorded artifacts. Append `--record` to each bank, fit, trial and report command to populate a fresh directory containing both Markdown commitments. Study paths are pinned relative to this checkout.

```bash
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 2 .venv/bin/python -m scripts.continual.flex_rate64_bank pilot
taskset -c 2 .venv/bin/python -m scripts.continual.flex_rate64_bank practice
taskset -c 2 .venv/bin/python -m scripts.continual.flex_rate64_practice
taskset -c 2 .venv/bin/python -m scripts.continual.flex_rate64_fit
taskset -c 2 .venv/bin/python -m scripts.continual.flex_rate64_trial
taskset -c 2 .venv/bin/python -m scripts.continual.flex_rate64_report
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_flex_rate64.py
sha256sum --check artifacts/cl2064_flex_rate/files.sha256
```

In the summary, combined and combined50 require simultaneous clearance and rise. Power and strict use rise alone. Each vector gives the total returns followed by runs reaching 1, 2, 3, 4 and 8. Encounter means are time in ms, lift in mm/s and simultaneous clearance in mm. Movement vectors give angular RMS speed, RMS jerk, jerk divided by speed and rapid turns per second. Paired means follow the two role keys in order.
