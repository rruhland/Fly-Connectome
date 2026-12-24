# CL852 · Is face travel visible once shoulder readings stop?

Use all five CL845 carry traces with natural expiry inside the original
two-second recording (84502, 84507, 84509, 84511, 84514). Reconstruct the
assigned actuator substeps from stored preparation and play references.
Verify every original measured pose. Keep the final reference for any
missing tail. No controller, ball, fingers or new decisions. Keep camera
geometry, roll, exposure, JPEG, timing and irregular frame delivery.
Independently cross moving blade and moving wrist mount on each fixed trace,
including rigid negatives. Assigned and crossed results must stay separate.

Measure signed vertical displacement over 100 ms, every 33 ms from expiry
through the window ending +500 ms. Compare the quantized pitch-encoder
Ready Jacobian, side ellipse displacement scaled by its apparent 76 mm
radius, and the Jacobian plus a wrist correction. Fit a single shrinkage
slope relating wrist vertical pixel changes to side-minus-nominal displacement
using only pre-expiry pairs. Also report an equal mean with the side estimate.
Test timing using receipt stamps directly, fixed 50 ms, previous CL845 carry
estimate, and true age for evaluation only. All image reconstructions are
delayed retrospective measurements, not forecasts. Report interpolation
availability and latency. Include the stale-at-read side comparator.

Use ground-truth rendered face positions only in scoring. Report absolute
error and signed errors, by tool condition and where four successive shoulder
counts agree, with ≥1 mm displacement as positive and ≤.3 mm as negative.
Inspect movement just before expiry if few positive stopped cases. Disclose
every miss. Stop any claim of resolution if carry-timed images do not reduce
error against the nominal proxy on flexible and assigned histories or if
the stopped group lacks positives. A five-history synthetic diagnostic cannot
establish a physical threshold, safe delay or online advantage. One worker,
≤100 simulation CPU seconds.
