# Vision 04 · One fixed view plus a moving camera

Use the TT1061 rendered left and wrist pair. Retain the learned rotary arm
and probe budget from Vision 03. Fit the left camera from the red blade.
Use the apparent area of a nominal 40 mm ball in that view to produce noisy
correspondences for a wrist lens expressed in the learned tool frame.
At test time use both rays when available. Fall back to the left silhouette
when the wrist silhouette clips. Use TT1050 centroid correction and TT1061
sphere geometry. No renderer camera pose, field of view, action teacher or
ground-truth object state supplied to the learner.

Score against the independent TT1061 registered hybrid estimates on shared
frames. Compare fixed only, wrist only and paired estimates and coverage.
Count clipped and missing samples. Run closed-loop goal motor with fixed
only and fused estimates on seeds 435–438. Record qualified flights, actual
sensor coverage and stops. Target below 15 mm median 3D disagreement on
available reference samples and at least half of Control 01's development
flight total with fusion. Preserve failed controls. Do not interpret the
test as validation on USB video. Real hand-eye geometry, grip, lens
distortion, sampling cadence and asynchronous delay still matter.
