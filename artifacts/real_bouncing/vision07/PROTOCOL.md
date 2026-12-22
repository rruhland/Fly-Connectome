# Vision 07 · One detector across the two domains

Measure the current live automatic appearance detector on the table and
moving wrist images of TT1061. Replay the same sensor poses with different
ball materials (orange, green, white and violet) and an invisible ball.
Use the original TT29 orange detector on the unaltered render as a
co-registered pixel reference only. Give each candidate only the new RGB
frames. Do not expose object identity, color, masks, physics or camera
geometry. Include a mid-flight color change. No manual initial circle.

Compare existing circles with an alternative accepting oblique elliptical
projections at the edge of a wide lens. Score agreement within 3 pixels,
missing observations, larger errors, center and radius errors, and false
detections on every empty frame. Exclude clipped or missing reference
marks from agreement, report exclusions and keep the empty condition
independent. This measures detector agreement, not ground truth. Use
development seed 472 and new seeds 8901–8908 with reproducible movement,
32 ticks sampled on alternate frames. Require improved wrist agreement
with no more than 1 percentage point less fixed-view agreement and at
most 1% empty false detections in each view. Report all per-color losses.

Run a separate check on the real stationary held and current camera
inputs where available. Keep the images and all camera coordinates private.
No physical ball drop is inferred from these checks.

## Candidate frozen after development

Fit radial ellipses with shape, fill and border tests when the enclosing
circle has low fill. Use area-equivalent radius. Include low saturation
bands for dark white shadows. Development exposed a red paddle as a false
ball in 4/15 empty table frames. Exclude large saturated red disks. Two
extra small candidates in the personal held-frame archive motivated a
2.1% short-side radius floor for neutral or corrected shapes. This may
exclude small distant white balls and large close red balls. Treat the
private frames as development data. Compare the whole change as a bundle.
