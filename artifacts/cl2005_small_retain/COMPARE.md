# CL2005 · Locked comparison

On [the pilot](pilot.json.gz) of 24 histories, 20 used fitted arms. Across the 60 fitted releases after the first, interpolating according to optical confidence gave 96 returns when updating both timing and rebound, and 86 with fixed timing. These included 14 and ten triples, with 26 and 23 weak returns respectively. Applying the change centered on the neutral rebound gave 72 and 74 total. Frozen CL2002 gave 77 and original CL1992 gave 96 with twelve triples. Keep the interpolation. On quick arms fixed timing gave 49 on twelve subsequent offers vs 41 updating both. Recheck that possible advantage separately.

## Treatment

Record the [roster](roster.json.gz) and [input hashes](inputs.sha256) after CL2002 is frozen. Each arm receives independent Ready starts but carries only acquired parameters and public observations from its own history. Compare both updates and material updates after the same initial calibration. Do not give the learner a phase indicator. Use paired proxy cameras with changed installations as earlier. No new fit. The only change after the pilot makes the latest-only control use both observations.

* **Both** starts with the CL2002 motion, rates and steering. After completed offers use the CL1992 guarded optical level, slope and measured body timing. Interpolate from the initial CL2002 rates to the corresponding CL1992 rates by the optical confidence. Use the same confidence for CL1992 steering.
* **Material** does exactly this with the original calibration's timing held fixed. No estimated timing from play enters the commands.
* **Frozen** keeps the calibrated motion coefficients and first-offer steering unchanged. **Latest** updates both based on only the last usable observation for each estimate. **Wrong** uses another calibration rotated three places with the fixed timing rule. Never exchange outcomes or fitted labels.
* **Blind** makes the same initial movement, ignores its readings and applies unmodified CL1992 between offers. **Prior** is CL1992 without calibration. **Stationary** is the same initial CL1992 motor frozen across releases. These CL1992 controls retain the original confidence contribution from timing evidence.

## Enrollment

1. **Steady** has 60 histories of six offers, six each in the ten CL1981 groups, seed 200520. All eight methods. Primary comparison counts offers two through six on the 42 fitted histories. Check the 12 weak fitted histories, other arms and first offers separately.
2. **Change** has eight initial installations with three matched trajectories each, seed 200530. Change arm response, material or both on drops four through six and restore the original on drops seven through nine. Fast arms switch to fitted and vice versa. Weak material switches to stronger and vice versa. Share the first three releases and all nuisance factors across the three comparisons, including gravity, friction, initial position, velocity and spin. Preserve the same camera and rotating sensor phases. Count each source installation once per change type. Test both, material, latest, frozen and prior.
3. **Lag** uses the first 20 steady histories. After the first offer assume the post-decrease positive response of shoulder and elbow persists on the calibrated arm. This isolates uncertainty about mechanical state on restart. Do not change the actuator law on the noncalibrated CL1992 control. Repeat both, material, frozen and prior.

## Decision

Prefer keeping a fixed timing estimate only if it beats both updates and frozen on later fitted totals even after excluding its single best history, without losing weak openings or fitted triples. Check adaptation separately against frozen and latest, and practical gains against uncalibrated CL1992. Report first and later gains and losses, time course and failures after changes and restoration. Include measured and issued motion over two seconds with waits, early pitch costs matched at similar speed, and held travel after expiry. Tests are repeated simulation on familiar response families. They cannot show safety, readiness, table retention or general skill transfer.
