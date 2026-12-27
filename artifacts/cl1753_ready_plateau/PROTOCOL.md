# CL1753 · Does a saved Ready v3 attempt contain motion after a pause?

The public logger at real-bouncing commit aa3cc1bef6b0 ends the measurement
stream before the separate return to Ready. A terminal sample can finish a
prior exchange. It cannot establish a post-stop observation series.
Measure only visible table-center motion during a pause inside the attempt.
Do not infer motor settings, safety, a stop time, or the source of motion.

Use a standalone standard-library reader. Require non-demo activation and
prior issued and measured movement on at least one of five arm axes.
Do not bridge late writes, substituted samples, gaps outside 16–55 ms or
reference mismatches. Inspect consecutive readings under one unchanged
target. The primary measurement needs exact encoder agreement on all five
axes. Separately show a one-count total range per axis. Never mix the two.
Keep the change ending a plateau out of the measured interval.

Only count table stamps whose entire assumed exposure-age range from zero
to 60 ms fits inside the observed pause. Show support at a fixed 40 ms as
a sensitivity test. These ages are assumptions. Require at least two face
centers with a continuous run of stamps 15–85 ms apart and no missing marks
between. Select the longest visible span per tolerance, without inspecting
its amplitude. Report timing relative to activation, visible coverage,
vertical range and return toward the starting height, sensitivity of the
range to removing one mark, and the range left allowing half a pixel error
per mark. Convert approximately at the 76 mm blade radius. If supplied,
summarize movement of the saved registration map at the survey center.
Never apply this map again to the already registered measurements.

Audit the public reader fields and estimate an optimistic support bound on
Desk 65 R8 using three rounded pitch axes and timing only. These extracts
lack full coordinates. On every CL1741 original and combined attempt in
both panels, convert available numeric observations up to expiry only.
Never add images. Grade against CL1746 blade motion over the same timestamps
using both the simulated camera ages and an assumed 40 ms. Report selection
counts, range error and large disagreements. Use synthetic fixed centers,
known reversals, missing marks, detector perturbations up to ±.5 px,
and an uncorrected 2 px camera movement. Verify the isolated ZIP on examples,
privacy of output, and unchanged input bytes. Do not infer any physical
performance from simulated or engineered examples.
