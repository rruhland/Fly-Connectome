# Body 08 · Learning through isolated feedback errors

[Design](PROTOCOL.md) · [Initial development](initial.json) ·
[Revised development](dev.json) · [Sensor](sensor.json) · [Drive](drive.json)
· [Mixed](mixed.json) · [Observer](../../../scripts/continual/bounce_feedback.py)

The observer learns the fraction of the gap between measured pose and
verified target closed in a single exchange. A reading outside the interval
from the previous pose to the target by more than five times the smoothed
absolute prediction error or 0.8°, whichever is larger, is suspect. Two
consistent readings allow a real offset to persist. The estimate supplies
control and wrist localization. The inverse and the competition between
the table and current motor exclude the suspect axis at every affected
endpoint, including the following velocity difference. Unaffected joints
and clean endpoints on longer intervals retain their evidence.

## Held simulation

Four drops per condition. Sensor injects one 2.4–3.6° error every 13
exchanges. Drive accepts the normal reference and applies 68% elbow
excursion, a ±0.009 rad wrist envelope and a brief periodic stall under
changed load. Mixed combines both, plus 0.055° standard deviation jitter,
stale readings, a camera turn and the [mixed body](../vision12/README.md).
Clean PAN uses the same camera and body without injected faults.
CL694 lacks the camera-turn response, so its four mixed losses cannot
isolate fault handling. Early counts rises by 1.5 s. Band is 12–20 cm.

| Controller | Sensor | Drive | Mixed | Total | Early | Band |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean PAN | 37 | 20 | 56 | 113 | 43 | 77 |
| CL694 | 16 | 16 | 4 | 36 | 33 | 16 |
| PAN | 38 | 21 | 43 | 102 | 42 | 42 |
| Learned estimate | 37 | 21 | 51 | 109 | 43 | 63 |
| Last position | 35 | 21 | 58 | 114 | 43 | 67 |
| Learned estimate, frozen inverse | 33 | 21 | 51 | 105 | 43 | 60 |
| Learned estimate, cold inverse | 22 | 14 | 18 | 54 | 45 | 21 |

On 72 replaced axis readings mean absolute position error against the
simulated encoder dropped from 2.985° to 0.042°. The last-position method
went from 2.990° to 0.107° on 79 readings of its own trajectories. None
of the replacements worsened the instantaneous position estimate.
The estimator left every drive-only reading alone, reproducing all four
PAN trial records. Output limitations still affect play.

The learned estimate gained seven vs PAN but lost four excluding the
largest change. Its four-rise lead over the matched frozen inverse came
from 14104 alone. The simpler previous-position fallback gained 12 vs PAN,
three excluding the largest change. It lost six, seven and two on 14102,
14103 and 14303. It passed the stated screen. The learned estimate did
not. Test the simpler fallback with matched controls before choosing
a physical mode. See also [recorded retargets](../body09/README.md).

Run `python -m scripts.bouncing.fault_score sensor drive mixed` in the
[practice simulation environment](../vision09/README.md). All injected
faults stay in the simulator. No Sandbox fault checks are altered.
