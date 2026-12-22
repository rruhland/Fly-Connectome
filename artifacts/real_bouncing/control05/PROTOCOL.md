# Control 05 · Learn the views using the same detector that plays

Use the TT1061 fixed + moving wrist apparatus with the Vision 07 Auto
candidate on raw frames throughout. No prior ball color or image label.
Use 32 short simulated probe episodes as in Vision 04, with extractions
at the intended 20 Hz camera rate. Fit camera parameters from five
measured angles, the table-derived arm map, a red blade and associated
40 mm ball silhouettes. The simulator camera geometry, labels, contacts,
ball locations, simulation clock internals and reward are excluded from
the learner. Known material and geometry interventions stay in evaluation.
No changes to archived studies or motor interface.

Compare a sequential fit using the original Vision 04 method to a joint
geometric fit that checks both measured radii and paired rays. Test color
switches throughout the probe and play stages. Use stereo intersection
with monocular fallback, explicit missing detections, the Control 02
causal arc conversion at 20 Hz and 50 ms latency, and direct commands at
30 Hz on the CL694 clock. No teacher detections during calibration or play.
Camera frames are synchronized in this screen. Encoders are sampled at
capture for registration. This is an optimistic timing assumption.

Development seeds 456–459 compare both fits with Goal. On independent
movements, use the original orange detector and registered TT1061 hybrid
estimate on a separate orange rendering to score position differences
for either calibration. Report counts and missing measurements. Calibration
quality screen requires lower median and p90 three-dimensional error with
no loss of coverage. Retain a diagnostic for stationary or rank-deficient
data. Development decisions must precede held trials.

Evaluate four seeds each at 9101 nominal, 9201 changed fixed camera, and
9301 changed fixed camera with Control 01 load. For each apparatus fit
fresh before opening evaluation. Include CL694, frozen and cold starts
on the same visual pipeline, Goal, Goal with motor frozen, and a stale
nominal registration on the moved apparatus. Report qualified bounce
counts in 6 s, first 1.5 s, rise error, changes by seed, loss of optical
stream, targeting errors and early termination. Compare against a passive
hold. Screen the benefit of recalibration against stale views separately
on both moved panels. Screen within-drop learning versus frozen and cold
and avoid a positive claim based on one seed or one displaced win.
All results are simulated and cannot establish a physical bounce.

## Selection after development

Select joint for the entire held panel. On separate movement frames,
median/p90 changed from 14.779/17.004 to 14.359/15.603 mm at unchanged
coverage. Development Goal counts were 4,8,5,9 sequential and 16,9,6,5
joint. Without seed 456 the joint fit loses two. This motivates testing
on new movements. Grade against registered reference only on independent
frames. Record the per-seed goal comparison and the first action change.
