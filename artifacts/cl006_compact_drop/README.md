# CL006 · Compact wrist camera in closed-loop bouncing

[Protocol](protocol.json) · [Results](summary.json) · [Simulation, controller adapter and verification](../../scripts/continual/compact_drop.py) · [Tests](../../tests/test_compact_drop.py)

**The wrist-only controller with timing from table practice failed the replication gate.** On one new release at four body settings it reached ten uninterrupted flights in zero of four cells. A simple 50 ms timing control reached thirteen and was still in play at 4.5 seconds in all four. These are paired simulations of a single launch. The controls use a supplied bounce skill and an assumed rebound of 0.8. The drop starts without prior bounce trials. The experiment does not show skill acquisition from scratch or transfer to hardware.

| Camera and timing | Native | 40% heavier paddle | 30% lower servo gain | Both |
|---|---:|---:|---:|---:|
| External + wrist, table timing | 13* | 13* | 13* | 3 |
| Wrist, table timing | 2 | 2 | 2 | 6 |
| Wrist, fixed 50 ms | 13* | 13* | 13* | 13* |
| Wrist, table timing with adaptation frozen | 3 | 3 | 2 | 13 |

An asterisk marks a time limit. The frozen controller in the combined condition dropped the ball at tick 268. Each other uncensored result also ends in an actual loss. The combined condition caused two simultaneous handle and blade contacts on different runs. Both count as failures. The identical initial release and motion through command index 9 precede the timing or view change at index 10. The first command difference between wrist table and frozen occurred at index 27 or 28, after contact.

## Where the difference appears

The table timing came from the [TT1970 fitted body response](../tt1970_wrist_chain/README.md), producing 61.24 ms of lead. At the same 120 mm target the first rise was 195–225 mm with wrist-only table timing and 155–179 mm at 50 ms. The direction of the discrepancy was consistent before the first adaptation difference. Triangulation with the external camera reduced the overshoot on the three single or nominal settings but increased it on the combined setting. This suggests checking joint timing and optical depth error separately. A shorter fixed lead remains the control to beat. No timing search on this release.

## Device and verification

The [CL004 visibility probe](../cl004_compact_view/README.md) substituted poses in fixed trajectories at 134°. Here a TT20 opaque compact board and bracket move with the simulated gripper, including their mass and geometry, with the standard 124° vertical lens at 384×288 and a TT1064 corrected paddle. The assumed camera calibration comes from the mechanical drawing and existing public link survey. The physical bracket, cable, mounting flex, lens and actual racket are unmeasured. The left camera pose is the fixed TT1060 setup. Hybrid uses triangulation with a monocular fallback. Only rendered RGB detections, calibrated optics, joint encoders and references enter the supplied controller. No simulator contact or physics values enter command generation. The [CL005 memory](../cl005_command_context/README.md) is a separate predictor, absent here.

All 2,769 joint commands were reconstructed from saved public histories. Each full tape was replayed on a separately constructed simulation, checking events, motor audit, score, time and independent flight criteria. Minimum modeled blade-to-gripper group separation exceeded 2.50 mm. The original TT1063 contact counter stopped verification when a simultaneous terminal handle contact ended scoring before blade bookkeeping. The [existing TT1091 verifier](../../scripts/experimental/tt1091_simultaneous_contact.py) checks both geometries, terminal time and absence of an award before accepting this case. The same assignment was reissued unchanged with that verifier. The `rgb` field in each file hashes actual input images. The nested trial's built-in image field is unused because the loop calls the RGB method directly.

## Reproduction

Use the repository environment with MuJoCo EGL. The archive stores a gzip receipt for each profile and role. The runner preserves existing receipts. In a separate checkout with the receipt files absent, execute the four profiles to regenerate recordings.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
for profile in native load gain both
do
    python -m scripts.continual.compact_drop "$profile"
done
python -m scripts.continual.compact_drop summary
python -m pytest -q tests/test_compact_drop.py
```
