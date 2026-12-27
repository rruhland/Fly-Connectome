# Follow-up · Does the visible stroke explain later blade motion?

The primary screen already revealed 173 motion flags in 202 simulated holds.
This separate exploratory question uses the same native histories. It must
stay separate from the blind comparison of interpolation. In CL1055 the
strongest single mode fitted during earlier play predicted some residual
motion during a later preparation. Here predict the immediate hold from the
stroke that just occurred. Test two modes because these simulations have two
sources of compliance. Their approximate frequency range was inspected.
Reserve actual parameters for grading.

Estimate vertical motion from the three rounded public pitch readings and
the fixed CL742 conversion. Jointly fit side image delay from zero through
60 ms in 5 ms steps, magnification and two damped responses from the
vertical paddle centers available by expiry. Use the integer frequencies
8 through 20 by two and 22 through 38 by four in radians per second, with
decay at one fifth frequency. Use ridge penalties 100 for scale around one
and 9 for the two optical mode coefficients around zero. Fit each frequency
pair to that stroke, marginalizing camera delay by taking its best value.
Carry cumulative residual costs to select frequencies across movements
within each history. Refit amplitudes from the current optical evidence.
Compare to restarting every stroke, freezing the first fitted response,
one mode, a generic fixed two-mode response (14 and 30, gains .5 and .25),
the last two visible marks' absolute speed extrapolated over 100 ms, and
a rigid hand. With no usable fit take the generic response and count missing
data. Fit on at least 12 marks and 5 mm pitch-based travel. No future frames.

At the first repeated five-axis reading in the first 400 ms, use the encoder
history to date to drive the response. Forecast 100 ms with no more measured
movement. Score against the native 600 Hz trajectory on exactly this window
using the larger of peak excursion in mm and speed divided by 50 mm/s.
Check mean absolute error, misses and false alarms at 1, first and later
exposures, actuator switches and restoration. Report any repeated readings
beyond the archived data separately. Count no activation and no expiry.
Compare also the true rigid paddle path in a diagnostic that suppresses
compliance alone. This last calculation is unavailable to the observer.

An offline prediction candidate should beat the current stroke alone, frozen
and generic by 10 percent on later predictions in both rosters for the
original player, and retain a positive difference omitting any setup.
Require no missed flags for any timing use. Never authorize a release,
infer physical clearance, or change real or simulated actions. This is a
retrospective test on reused simulations and gives no hardware validation.
