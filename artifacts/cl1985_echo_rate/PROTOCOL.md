# CL1985 · A motor memory learned across sampling rates

The recorded arm lag and its movement at a held target are large compared
with one bounce. Compare actuator evidence from three separate sources,
then apply each estimate to the same chronological pitch references on the
user's previously recorded arm. The target is familiar to this research
program but excluded from the acquired model. No activation is discarded.

Use the first 24 CL1790 original games at the simulated 60 Hz, another
SO-101's isolated large 50 Hz steps and independent small 30 Hz movements
recorded with two gain settings. Weight recordings rather than individual
high-frequency repeated readings. Treat the gain settings on one setup as
correlated evidence. Do not infer the real arm's electrical configuration
from the other robots. Use only public timestamps, issued positions and
measured positions. No camera, dynamics state, action teacher or device.

Learn a causal, time-indexed response to a change of reference. Every
forecast precedes its own measured outcome and uses only that history.
Account for the measured timing of prior commands. Use nominal remaining
time to the next encoder reading on the recorded target. Compare a model
using only table play, one using only the large steps, one using small
movements, the average prior and a cold prior. Compare frozen, initial
state restored at each activation, and continued updates across all
activations. Keep a simple hold and a velocity forecast. Also test the
importance of modeling the previous motion separately from the initial
reference response. Use RLS or other direct non-gradient updates.

Primary comparison on 18 Desk 65 activations, the first five predictions
after activation in each, and separately the eight Reactive 8 cases.
Compare all 413 available next measurements, the error of the projected
rigid lift, and mistakes during retained targets. Use a model on a new
movement only if it improves actual prediction over reset and a simple
hold. Compare the observed performance in the absence of optical labels
with complete responsive control separately. This cannot show that a
bounce occurred or that a real movement is safe.
## Denominator correction

The original 413 count includes the 18 initial readings. The first
score assertion stopped before producing a report. There are 395
measured transitions. Keep all 413 readings and score the predictions
on those 395 successive differences, including 90 in the first five
per activation and 40 in the most recent eight openings.
