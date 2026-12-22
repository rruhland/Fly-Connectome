# Body 08 · Separating a bad reading from a bad response

Inject simulated feedback faults before the Sandbox test bus reads a
joint. Constrain the simulated drive after the bus has accepted a
reference. A successful register write does not prove physical movement.
Keep raw measurements in the log. Do not modify the Sandbox owner.

Learn a per-joint response to verified reference changes. If a sample is
far outside both the previous pose and the requested target, use a causal
estimate for the camera and command only. Check agreement on the next
exchange. End the incomplete inverse history before it can learn from
an estimate. Preserve accumulated evidence. Compare using the last
accepted position for that one sample. A blocked joint remaining near
its last position should still provide evidence.

Develop on 473 and 474. Freeze before four new releases each for
isolated encoder spikes (14101–14104), weak or clipped output under
changed load (14201–14204), and a mixture of single-sample spikes,
encoder jitter, stale readings, a short wrist stall, reduced torque,
changed ball physics and a camera turn (14301–14304). Alternate wrist
offset as in Vision 12. Keep the same disturbance schedule per seed,
also for CL694, unchanged PAN, filtered frozen, filtered cold and
last-position controls. Include PAN on the same body without injected
faults. Measure clean pass-through against PAN, corrected and worsened
readings against evaluator-only encoders, early and total qualified
flights, target-band counts, losses and concentration of gains.

Require improved corrected-sample position error and additional flights
versus PAN across the sensor fault panels after removing the best gain
to offer a separate attended mode. Distinguish learning effects from
simple rejection of one-frame spikes. No automatic controller change.
