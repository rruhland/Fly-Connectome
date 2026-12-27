# CL1927 · An early warning from blade movement

**All four replacements were flagged under both ball laws, 53–95 ms before the first eligible contact.** Only one of three active restorations was flagged per law. The fourth restoration never activated. Two false alarms in 19 active later drops on a steady blade. Keep this as a diagnostic. It misses the required 75% detection and 10% false alarm limits.

[![Matched change in observed motion at replacement and restoration](warning.png)](warning.png)

## What was measured

[Roster](PROTOCOL.md) · [Warning plan](WARNING.md) · [Learner](../../scripts/continual/blade_warning.py) · [Scoring](../../scripts/continual/blade_warning_score.py) · [Individual predictions](results.json.gz) · [Summary](summary.json)

Use the first optical revision of [CL1921](../cl1921_contact_response/README.md), before issuing that read's command. Compare downward travel of the face center in the side camera against what the encoder readings imply for a rigid paddle. Retain separate absolute ball and blade coordinates. Use current horizontal motion to estimate camera age, measure vertical displacement relative to the first ten detections, and convert pixels to millimeters by the held blade radius. Interpolate the observed displacement at 4 through 16 mm of increasing encoder travel. Cap each query at observed support. Average the ratios of corresponding displacements. Require at least 4 mm of travel. A change in this gain of more than .15 from the preceding usable gain raises a warning.

The threshold came from inspecting the earlier CL1921 stress histories. It caught six of eight transitions with one false alarm there. This development panel cannot confirm the method. The CL1925 tests and two plans were fixed before seeing CL1925 outcomes.

## Paired releases

[New camera generation](../../scripts/continual/blade_warning_panel.py) · [Verification](../../scripts/continual/blade_warning_verify.py) · [Verified records](stress.json.gz) · [Matched comparison](../../scripts/continual/blade_warning_audit.py) · [Scores](comparison.json)

Use all four [CL1925](../cl1925_switch_evidence/README.md) rehearsal setups, each with six drops at each of two material laws. On drops three and four replace just the blade response with the next setup's pair of simulated elastic modes, wrapping around. Render both ball laws to expiry from preparation for all 16 replacements. Independently reproduce commands, measured pitch, collision records, blade parameters and 26 timing grades. The earlier Ready fit, arm dynamics, camera, launch, ball and perturbation settings match. As the new response can affect observations, 13 of 16 pairs retained identical five-axis commands before the warning, 14 retained identical pitch commands. Both held controls stayed idle. Reuse unchanged releases for every remaining slot. All movement includes prior bounce practice and ordinary automatic preparation.

Reset only at history boundaries. Keep each material steady, then switch it on drops three and five in both directions as separate evaluations of the same trajectories. In each case compare the original blade with the temporary replacement. The sequences reuse observations. They are not independent replications.

| Warning reference | Transitions detected / 7 active | Other flags / 12 active with replacement | False flags / 19 active with unchanged blade |
|---|---:|---:|---:|
| Last movement | 5 | 2 | 2 |
| First movement frozen | 4 | 1 | 0 |
| All earlier gains | 4 | 0 | 0 |
| Rigid gain of one | 5 | 5 | 9 |
| Fixed image age | 1 | 0 | 0 |
| Generic commands instead of encoder response, fixed age | 3 | 1 | 1 |
| Encoders vs generic commands, no blade measurement | 0 | 0 | 0 |

Counts above apply to either steady material. The last-movement rule gave the same counts with either material switch order. With the blade unchanged, a material change coincided with one false alarm on seven active transition drops in each order. The same release, 192515, flagged with steady materials. A warning can therefore occur without a body or ball change.

On each of the eight matched first replacements and six active restorations, the *continuous* discrepancy was larger than the original. Average increase .138 on replacement and .073 on restoration. Both remained positive when omitting any one setup. On 192511 the blade was restored but neither branch activated. A warning on 192512 used the preceding active movement on the replacement. This still counts as a false alarm for that slot. No alarm occurred on the second consecutive movement with the substitute blade.

## Which response should predict velocity?

Use the CL1921 forecast with its public continuation of the known rehearsed movement. Carry the joint fit across all earlier active movements. Pool the face responses of earlier movements within .15 of the current gain with the current prefix. With no match use the rigid projection. Compare the same calculation using all, latest, first, or only dissimilar face memories. Use only completed observations from the movement experienced. The alarm-only control uses the rigid prediction on warnings and all memory otherwise.

Mean absolute speed error in mm/s at the seven active blade transitions within each 24-offer sequence follows. The two switching rows change the ball and blade together.

| Material | Similar | All | Latest | Frozen | Dissimilar | Rigid | Alarm only |
|---|---:|---:|---:|---:|---:|---:|---:|
| Constant | 44.3 | 55.5 | 69.6 | 49.5 | 59.6 | 55.4 | 47.5 |
| Speed dependent | 42.2 | 59.3 | 75.7 | 53.4 | 67.4 | 54.6 | 46.9 |
| Constant first | 41.6 | 59.4 | 77.3 | 53.2 | 67.0 | 53.9 | 47.1 |
| Speed dependent first | 42.8 | 53.7 | 67.7 | 49.6 | 59.7 | 56.0 | 45.9 |

The gains over all and latest survived omitting any setup. On the constant ball most benefit came at replacement, 88.6 → 66.6 mm/s, with regression on restoration, 11.5 → 14.4. With unchanged blades the 19 later errors averaged 17.62 → 17.45 on constant and 17.35 → 17.51 on speed dependence. The no-regression requirement failed. No active new comparison had speed at or below 50 mm/s at this encounter. Recall raised no such false warnings but sensitivity to a genuinely slow opening remains untested here.

## Consequences for the original movement

The detector changed no issued action. On constant 192509 the pre-decision commands matched and speed rose from 169 to 280 mm/s. The first eligible rise increased from 67.7 to 86.8 mm, but the following contact disappeared. The next offer 192510 gained a powered pair. Across the 16 matched replacements, three pairs were lost and one gained. Every opening remained, no triples.

| Eight matched offers per row | Powers 45 / 50 mm | Floors | Rapid issued / measured | Measured °/s | Measured jerk per speed | Mean 500 ms tail ° |
|---|---:|---:|---:|---:|---:|---:|
| Constant original | 11 / 10 | 10 / 8 | 5 / 3 | 20.54 | 428 | .124 |
| Constant changed | 10 / 8 | 9 / 8 | 4 / 2 | 20.50 | 428 | .196 |
| Speed dependent original | 13 / 12 | 12 / 12 | 7 / 3 | 19.88 | 428 | .161 |
| Speed dependent changed | 12 / 12 | 12 / 12 | 9 / 2 | 19.77 | 440 | .131 |

Powers require consecutive upward contacts above 50 mm/s reaching 45 or 50 mm before expiry, starting with collision two. Floors sum per-offer minima over 13 timing shifts within ±10 ms. Movement covers all five axes at the common shorter clock. Each tail uses the actual expiry of its own trajectory.

A better test would distinguish loss of an established response from return to an earlier one while controlling camera age and changing the preparation. The models do not identify actual hardware coupling or authorize movement. No live software, hardware, sealed evaluation or player changes.

## Reproduction

[Tests](../../tests/test_blade_warning.py) · [Chart code](../../scripts/continual/blade_warning_plot.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and dependencies through CL1925. Retain both CL1927 plans in a separate copy with generated files absent. Recorded CPU 77.23 s for rendering, 38.87 verification, 26.45 scoring, 1.65 comparison, 1.56 chart. Total 145.75 s using unrounded values, excluding development inspection and testing. Timing receipts and resulting pins can vary.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
for part in panel verify score audit plot
do
    taskset -c 3 .venv/bin/python -m scripts.continual.blade_warning_${part}
done
taskset -c 3 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_blade_warning.py
```
