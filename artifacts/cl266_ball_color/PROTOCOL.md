# CL266 · Does the wrist observation survive a change of ball color?

[Previous first drops](../cl197_mapping_drop/README.md) · [Original RGB mask](../../scripts/experimental/tt29_fast_camera.cpp)

The existing detector requires a red minus blue difference of at least 64 and a particular green fraction. A real table tennis ball may be white. Before testing transfer of a control policy, isolate the effect of changing the rendered ball to neutral .95 RGB while leaving the tool, camera, light, background, dynamics and recorded joint commands unchanged. This is a paired observation test on simulation.

## Split and controls

CL197 release 0 is for development. A rendering check was launched there before this protocol. Freeze the candidate before scoring other paths. Use the eleven-shot table-memory tapes labeled `six`. Evaluate indices 1, 2, 5, 6 from panel A and 8, 11, 12, 15 from panel B. Each set covers both physics profiles, both signs and two twist magnitudes. Replay every command frame including clipped and missing sightings. Check ordinary RGB hashes against the saved traces and exact native records after stepping. A mismatch invalidates the comparison. The paired renderer may change material or geometry color only.

Use the original orange detector on the ordinary frame as a reference for the silhouette. Compare the same detector on white to an automatic detector that can use neutral components when the orange detector is silent. Also evaluate automatic detection on orange. Use only the current RGB frame as input, with no optical pose, material IDs, past tapes, release metadata or paired frame. Report compute cost. Do not tune on the scored panels.

## Decision

On each path measure the fraction of reference sightings with a detection within Euclidean distance 2 pixels of the reference center and within 10% of its area-derived radius. Missing estimates count as errors. Count extra detections when the reference is silent separately. Compare first detection times. Advance to closed-loop simulation only if in **each** panel, on both colors, at least 95% of the pooled reference sightings match, no more than one extra detection occurs, and the first matching detection on every path is within two command frames of first reference visibility. Report per-path variation. If the automatic detector fails, inspect the main cause before committing to a different sensing strategy. Do not interpret an extra detection as a verified false positive, since the reference itself may miss the ball.

A pass would support one controlled change in appearance. This comparison cannot establish accuracy under real lighting, continued bouncing under feedback, or acquisition of a new skill. Any closed-loop follow-up needs fresh releases and a control without transferred calibration. No physical operation.
