# CL1996 · Can a small public overhead sensor deliver the early racket cue?

Opt-in simulation engineering only. Use committed CL1962, CL909 practice
and CL914 development transfer, in original order. No protected or new
games, CL1993, physical devices, player or launcher changes. The full
overhead renderer and the assisted public ball tracker remain explicit
assumptions. Never supply scene geometry, seed, opponent requests,
collisions, future readings or simulator state to a detector or predictor.
Camera pose and view are fixed. The prediction target is the later public
flight estimate. No controller training or backpropagation.

The first three opportunities in CL1962 practice had 318 nonmissing
views from 159 recoveries, centers at x 275–361 and y 44.6–143.9, widths
40–46 and mean rim thickness down to 3.4 pixels. Keep original angular
pixel spacing. Render a 192×192 top-center window corresponding to rows
0–191 and columns 224–415, including its own offscreen buffer. Keep
multisampling initially. Reject clipped and ambiguous silhouettes. Feed
only RGB to the detector. Use the existing CL1962 prediction features and
two-read simulated delay, deciding four ticks after recovery +4. No extra
resampling to replace missed detections. Run every scheduled exposure
before judging it. No frame removal by appearance, timing, sign or outcome.
Report prediction fallbacks. Separately simulate dropping inputs whose
measured acquisition plus detection exceeded their two-read allowance.
This sensitivity is distinct from the fixed-delay algorithm comparison.

## Matched engineering pilot

Use the first four CL909 carry games (17 recoveries, 34 requested views)
with signed native replay and exact event and placement checks. Compare
the original full CL1962 overhead camera and window in alternating order
at identical physical instants. Read only on even ticks from each public
recovery +4 through +6. Compare the full measurement to its archived
CL1962 value. Compare raw pixels to the same crop of the full image and
report differences. Compare center displacement, width, slope, thickness,
detection coverage and side-prediction changes. Preserve the old ridge
model fitted outside each whole practice game. Keep absences and failures.

Use one CPU with no planned same-core co-tenancy for timing. Include
first-use frame costs and time the render and detection separately in
CPU and elapsed time. Record the complete acquisition plus detection
p50, p95 and max and the fraction finishing in 33.33 ms. Time startup
and native replay separately from those measurements. Do not infer a
real-time closed loop from sensor service times.

Advance a view for wider testing if p95 elapsed improves by at least 3×,
at least 95% of all requests finish in two 60 Hz reads with valid detections,
maximum center drift stays within one pixel on paired detections and no
correct original side becomes incorrect or unavailable at fixed delay.
If the multisampled candidate misses the timing target, allow one repeat
without multisampling and audit the same criteria, including optical drift.
Do not tune the camera to misses. After passing, check all 24 CL909 and
24 CL914 archived games and all timing gates, reporting low-side transfer
and displaced wins at fixed and measured delays. No new play claim. Require
a separate protocol before acting with altered cues in complete games.
