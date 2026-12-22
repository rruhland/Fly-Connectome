# Vision 11 · Low-light recovery

[Protocol](PROTOCOL.md) · [Development](dev.json) · [Held](test.json)

A live comparison on the already running Vision 08 monitor used the
same 120 decoded previews per camera for both detectors. Fixed-camera
detections went from 38 to 119. Wrist detections went from zero to 120.
All detections from both methods were within seven pixels of the
identified stationary object. The revised detector preserved all 38
old detections within three pixels. Time-aligned pairs rose from zero
to 119 with 118 consecutive pairs. Preview delivery was 20 Hz. Revised
p95 processing took 11.20 ms fixed and 12.22 ms wrist on this run.
Earlier raw Vision 08 windows of 200 frames gave 42, one and five
usable pairs as the room darkened. The JPEG comparison and raw windows
have different lighting and compression. This stationary check cannot
prove accurate localization during motion.

Auto now tries additional saturated and neutral layers for missing
or tiny candidates when the 90th percentile of image brightness is
below 105. The layers scale with measured brightness and exclude
small highlights. Start the updated monitor to use it on raw input.
A running older server keeps its loaded detector.

On held simulated wrist images dimmed to 30% brightness, matches went
from zero to 113/113 each orange, green and violet, 111/113 white and
104/113 switching colors. Excluded 15 clipped or small images per
condition. Fixed-camera results were unchanged as were all responses
at full brightness. Neither method detected anything on the 512 empty
images across both cameras and both levels. Uniform scaling omits
real sensor noise, blur and exposure lag.

Run `python -m scripts.bouncing.material_score --lighting` with the
project environment. Use `python -m scripts.bouncing.compare_live --dim`
with a running Auto monitor to compare previews without saving images.
The recorded stationary reference is specific to this position and is
never used by either detector.
