# CL837 · Register local housing patches after leveling the apparent blade

CL831 remains conditional on the grip and appearance. Its images and failures
are known. This pilot uses the published CL829 side.png as one synthetic
reference. Its pixels were inspected to choose patches on the wrist motor,
camera housing, forearm and link. No new outcome has been examined.

Use only five stationary side images with the existing detector. Transform
the arm into coordinates in which the apparent blade slope and radius match
the reference. Find a common 2-D shift by image correlation, then register
the local patches separately. Discard the common translation. Predict grip
angle directly from relative patch motion and apparent ellipse geometry
by a regularized linear fit. Reject weak whole-template alignment or missing
face and count zero correction. Compare no correction, frozen CL831, CL831
refit and the same patch method without the camera housing. Use the same
synthetic supervision for the two new fits. No camera matrices, masks,
posture readout, motion, setup ID or previous offer enters the estimate.

Assume CL829 level base, fixed Ready posture, similar appearance and its
silhouette compositing. Train on 384 independent synthetic poses of the tool
and camera, varying room, gain, shade, jaw, grip, roll and placement, with
mild variation in dark color and wrist camera mounting. This is a supervised
prior for this arm. The relative motions are image measurements. No detector
training from privileged landmarks.

Repeat CL831's 32 shifted-pivot cases. On 24 fresh wider camera draws with
independent grip placements around the 92 mm pivot, compare (1) existing arm,
(2) changed dark/light materials, (3) displaced camera mount, (4) both plus
dark background clutter. Add an arm-absent challenge in clutter. Preserve
paired contrasts and inspect the worst failure. Score every case even on
abstention. Require ≥90% coverage, ≥75% within 1°, under 1° mean absolute
error, no errors over 2° and improvement over zero and frozen CL831 on
each independent arm panel. Require abstention on absent arms. Reject the
general version on any failure. Do not retune. No action or physical claim.
Single worker, 240 CPU seconds maximum.
