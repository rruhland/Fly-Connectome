# Monocular range and rebound on the shared wrist

[TT1371](../../scripts/experimental/tt1371_wrist_planes.py) fits one impact and two velocities to a short history of moving-camera observations. Each orange centroid supplies two planes through the optical center. The known 40 mm diameter supplies a third, weaker constraint on axial distance. With the lens tilted, the projected silhouette grows along the radial direction. Its area correction uses the slant of the capture-time ray.

For each possible bounce time, damped motion under gravity gives a linear least-squares problem. A coarse search covers 240 ms in the past through 170 ms in the future. A second search at half-millisecond spacing discounts large residuals from the first pass. The calculation can use rays straddling the bounce even if the camera missed the descent. It retains up to eleven sightings. A gap over 120 ms clears the ray history. The last fitted crossing can supply predictions for up to 145 ms without an update. The earlier wrist tracker supplies fallback readings and helps reject outgoing flights.

The [TT37 optical bank](../tt37/rebound.npz) supplies the distribution of incoming velocity, the estimated bounce height and the impulse prior from [TT1121](../../scripts/experimental/tt1121_wrist_rebound.py). The tracker uses TT1110 calibration learned earlier with an external camera. Play uses wrist RGB at 30 Hz and encoders at 60 Hz. No native ball measurements, opponent states, commanded placements, score events or simulation rollouts enter the flight fit. The optical constants, noise model, validity bounds and time windows are engineering choices. This is a development analysis after inspecting errors on both histories.

## Fixed trajectories

[TT1370](../../scripts/experimental/tt1370_practiced_history.py) reissued the original TT1349 commands and verified all RGB hashes, ball state labels and event streams. It saved only extracted silhouettes and encoder-derived camera poses in the [observation file](../tt1370_practiced_history/observations.json.gz), alongside provenance. TT1345 already provided [observations](../tt1345_wrist_history/observations.json.gz) for the standard pose. [TT1372](../../scripts/experimental/tt1372_plane_review.py) fed the observations to the new tracker in order, using the original optical readout for fallback. The evaluator selected incoming ticks with longitudinal position between −1.53 and −0.50 m and velocity below −1.1 m/s. Both algorithms see the same images and arm motion on each history.

| History | Common control ticks | Median position error, mm | 90th percentile, mm | Median velocity error, m/s | 90th percentile, m/s |
|---|---:|---:|---:|---:|---:|
| Original pose, previous → new | 68 of 103 | 14.84 → 6.95 | 103.60 → 30.49 | 0.120 → 0.093 | 1.882 → 0.610 |
| Practiced pose, previous → new | 99 of 118 | 25.69 → 10.17 | 110.07 → 23.45 | 0.438 → 0.097 | 3.424 → 0.300 |

Coverage on the original pose remained at 68. On the practiced pose the new fit supplied seven additional estimates. Across all 106 available estimates its medians were 11.29 mm and 0.108 m/s. Control ticks include propagation between exposures. Repeated ticks within one flight are correlated. No conclusion about success on new games follows from these historical errors alone.

[Full metrics and hashes](summary.json) · [Closed-loop trials](../tt1374_plane_pairs/README.md)
