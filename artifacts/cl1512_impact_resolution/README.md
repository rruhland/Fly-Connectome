# CL1512 · The first sampled overlap can reverse a return

[Protocol](PROTOCOL.md) · [Evaluator](../../scripts/continual/impact_resolution.py) · [Analysis](../../scripts/continual/impact_resolution_score.py) · [Measurements](results.json) · [Tests](../../tests/test_impact_resolution.py) · [CL1511](../cl1511_fault_stability/README.md)

**All four nominal forward-speed differences reversed when the evaluator exchanged the first sampled overlap of the ball and blade.** All four projected winners reversed too. At both fine resolutions every nominal difference fell below half its original magnitude. This meets the preregistered criterion for sampling to dominate those large speed differences. The retained update did consistently increase the signed speed of the striking point. Its more reliable effect at high resolution was to send the ball **upward**.

These are four selected development decisions, three prior faults and one prior win (15518). All 24 active reissues, including both height perturbations, matched CL1511's complete motion hashes, contact times, separation velocities and legal awards. The active result stays **7 retained and 4 omitted** across 12 opportunities. No new policy or native qualification.

## A controlled test at contact

Both arms in a pair use the same time window. It starts two native steps before the earlier first sampled contact pose and lasts 33⅓ ms. A separate model starts from each branch's full integration state. It keeps the original piecewise-constant motor targets, torque caps and external inputs including air forces for their original durations. At 1× we reproduced the integration state at every native boundary, including warm starts. The 2× through 16× runs subdivide each interval without speeding up the commands. They integrate the coupled arm, paddle and ball. Only this short window changes. The controlled inputs include the original speed-dependent caps and air forces, so this is a local sensitivity check.

The reported event time follows the step where contact was detected. We measured the point's signed normal speed at the **start** of that step from blade center motion and rotation, checked against the point Jacobian and pre-step velocities. Contact normals matched the blade faces. Rotation changed the signed speed by up to .150 m/s at 1×. First sampled overlap ranged from .049 to 8.261 mm at 1× and .005 to .574 mm at 16×. Peak compression later in the simulated impact still reached 11.76 mm at 16×. These are soft-contact solver distances, with no real racket calibration.

The exchange moves the simulated ball along the normal at that first sampled pose to match the other arm's overlap. Incoming velocity, arm state, face and point drive stay fixed. This deliberately discontinuous test isolates sensitivity to initial overlap. It cannot be used as an action or observation.

## What changed

Each pair is **retained / omitted**. The nominal drive, loft and speed differences are retained minus omitted. Overlap is in mm, loft in degrees and velocities in m/s. Forward speed is measured at the same physical endpoint after separation, a little later than CL1511's separation event.

| Launch | First overlap | Δ drive | Δ loft | Δ forward 1× | With depths exchanged | Δ forward 8× | Δ forward 16× | Δ upward 16× |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 3456 | 6.263 / 2.278 | +.075 | +.70 | +.334 | −.228 | −.011 | +.017 | +.132 |
| 15766 | .049 / 8.261 | +.061 | +1.86 | −.426 | +.312 | +.001 | +.029 | +.205 |
| 8806 | 7.228 / .562 | +.054 | −.01 | +.396 | −.240 | +.014 | +.012 | +.054 |
| 15518 second | 5.507 / 2.598 | +.031 | −.06 | +.285 | −.181 | +.044 | +.046 | +.029 |

15766 had **equal recorded times**. Its retained stroke drove faster but the first overlap was 8.212 mm shallower. The ball gained 1.531 m/s less forward speed in the first integration step alone. Later forces recovered part of this deficit. A one-step time difference cannot identify the mechanism.

Across all 12 pairs the retained contact point drove .030–.081 m/s faster at 1×. Exchanging depths reversed all 12 forward contrasts, including two smaller than .01 m/s. Nine met the joint reversal and attenuation criterion. None met the robust forward criterion. At 8× and 16× all 12 upward contrasts were positive. At 16× they ranged from +.023 to +.205 m/s.

**How much of this comes from orientation?** A descriptive calculation added after the runs separates the normal and tangential velocity changes. For an initial unit normal n, incoming velocity v and signed point drive u, write the measured exit as v + r (u − n·v) n + tangent. Here r is the measured normal change divided by closing speed, including all subsequent dynamics in the window. Apply the exact difference rule for products, multiplying each factor's change by the other's pair mean. At 16× the drive term added .028–.110 m/s forward across the 12 pairs. The orientation term cost .011–.137 forward and added .012–.134 upward. At 1× the term from the change in r alone accounts for +.282, −.390, +.336 and +.231 m/s forward in nominal row order. These components are accounting identities. The controlled depth exchange supplies the intervention.

## Where the ball would land

Project each separated ball in the existing isolated net and table model, with native-step gravity, spin, lift and drag. Count a first far-side top contact even after touching the net. There is no player or opponent in this projection. The 1× projections agreed with all 24 native awards. Below, 10 means retained alone, 01 means omitted alone, 11 means both and 00 means neither. Heights are ordered −1 mm, nominal, +1 mm.

| Launch | Active native | Depths exchanged, projection | 8× and 16× projection |
|---|---|---|---|
| 3456 | 01 · 10 · 10 | 10 · 01 · 00 | 00 · 00 · 00 |
| 15766 | 00 · 01 · 11 | 00 · 10 · 11 | 00 · 00 · 10 |
| 8806 | 00 · 10 · 00 | 00 · 01 · 00 | 00 · 10 · 00 |
| 15518 second | 11 · 10 · 10 | 11 · 01 · 01 | 11 · 00 · 00 |

Both fine resolutions agreed on 24/24 projected endpoints and matched 17/24 native awards. Only 8806 retained a nominal advantage at both, and it disappeared at both shifted heights. The largest 8× to 16× changes were .042 m/s forward and .023 upward for individual shots, and .029 forward for a paired difference. The small forward differences have unresolved numerical uncertainty. In particular the 8806 nominal projection failed for both arms at 4×.

Preserve the native benchmark. For future motor experiments, first test whether a bounded joint change can increase delivered drive while holding blade orientation steady across small arrival errors. Check vertical and forward margins separately and reissue previously won returns. Keep the evaluator's depth, forces and clock phase out of learning.

## Reproduction

Use the native CL1511 environment with MuJoCo 3.17.0 and a single CPU. The analysis and tests read the saved measurements without loading the simulator. Regeneration writes exclusively in a disposable checkout with no existing CL1512 results file.

```sh
python -m scripts.continual.impact_resolution_score
python -m pytest -q tests/test_impact_resolution.py
python -m scripts.continual.impact_resolution --pilot
python -m scripts.continual.impact_resolution
```

The full panel recorded 93.98 CPU seconds including compiler children through measurement, 95.17 through process exit. The successful rehearsal took 17.36 CPU seconds through exit. An initial rehearsal stopped before scoring on exact binary equality of the XML time interval and took 13.64 CPU seconds. The timing check accepts XML rounding within 10⁻¹⁴ s. Total simulation commands cost 126.17 CPU seconds through exit, excluding tests and analysis.
