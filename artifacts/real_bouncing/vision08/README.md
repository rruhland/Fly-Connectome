# Vision 08 · Recovery in changing illumination

See [protocol](PROTOCOL.md), [development scores](dev.json) and
[held scores](test.json). The extra masks split bright saturated regions
from a darker connected component. They compete on acquisition if only a
small mark is detected, and on a miss. They reuse the existing appearance,
shape, continuity and edge scores.

## Live stationary checks

The wrist camera intermittently lost the stationary ball under changing
light. A preview-only comparison was also attracted to a small green mark.
On 11 previously saved raw view pairs, the extra masks recovered two
otherwise missing wrist candidates, with all existing candidates unchanged.
These images informed development.

On 120 simultaneous JPEG previews per camera, table detections were
120/120 with each method, all within 3 px of each other. Wrist detections
were 115 vs 120 with zero agreements within 3 px. Median revised processing
time was 10.79 ms on the table and 7.23 ms on the wrist, 95th percentiles
11.77 and 9.53 ms. In a subsequent 120-frame wrist check, the original
preview tracker marked the small distractor on 117 frames, with no marks
within 5 px of the previous ball location. The revised preview tracker
was within 5 px on 117 frames. The original raw tracker was within 5 px on
82 frames, with 84 detections. JPEG compression changes the task.

After installing the revision, a separate 10 s raw window delivered
20.0 Hz per camera, 200/200 detections and outlines in each, zero inferred
reversals, and 200 table and 198 wrist centers within 5 px of their
respective stationary references. Wrist radius varied from 23.1 to 30.6 px.
Depth from apparent size alone remains uncertain. These are repeatability
checks on one resting object. There are no labeled moving or empty physical
trials here. Illumination changed across checks.

## Held simulation

Both versions matched the same number of usable orange reference marks
within 3 pixels in each condition. On the fixed camera, orange, violet and
green were 127/127 each, white 102/127 and switching 113/127. On the wrist,
orange was 108/111 and the others 111/111 each, with 16 excluded per
condition. No detections on 127 empty views per camera for either method.
This preserves simulated accuracy. It supplies no evidence for moving
ball improvement under real motion blur.

Run from the checkout with the project environment, OpenCV and MuJoCo.

```sh
python -m scripts.bouncing.material_score --rescue --dev
python -m scripts.bouncing.material_score --rescue
python -m scripts.bouncing.compare_live --rescue
```

The last command needs a running Auto monitor at normal exposure. It
compares decoded previews without storing images. The output timing columns
are baseline, revised, then time from frame receipt through both passes.
