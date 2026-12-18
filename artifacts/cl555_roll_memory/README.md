# CL555 · A camera estimate of the mount rescued four simulated drops

[Plan](PROTOCOL.md) · [Player](../../scripts/continual/roll_memory.py) · [Verifier](../../scripts/continual/roll_memory_score.py) · [Pilot](pilot.json) · [Full results](results.json) · [Real-shape limitation](../cl556_plane_check/README.md)

Use one pre-release external image to initialize the lateral velocity correction suggested by CL554. Express the inferred change of normal along the public arm model's wrist roll direction. Each new optical forecast scales that change by closing speed and the CL549 table response. Add this to the transverse channel of CL542. After the estimated encounter, the continued model uses the component of observed velocity along the roll direction to update this one quantity. The initial estimate carries the weight of two observations. The estimate is limited to ±.05 in normal displacement. No commanded height, landing location, outgoing velocity or repeated stroke. The learned joint inverse still uses the supplied rest posture, estimated crossing time and designed speed maintenance. All moving arms update that inverse. Every simulation starts with no previous bounce data.

Each rig has its own release and physical settings, matched between opposite rolls. The single image estimates were −.75°, +1.25°, −1.75° and +1.25° in column order. Actual roll is hidden from the player. Both cameras deliver staggered observations during the drop.

| Qualified flights, six seconds | High −.91° | High +.91° | Shifted −1.18° | Shifted +1.18° | Total |
|---|---:|---:|---:|---:|---:|
| Survey and continued correction | 17 | 14 | 15 | 16 | 62 |
| Survey held fixed | 11 | 18 | 13 | 16 | 58 |
| No survey, continued correction | 4 | 11 | 4 | 5 | 24 |
| Unchanged CL542 | 4 | 4 | 3 | 3 | 14 |
| Stationary | 3 | 2 | 2 | 3 | 10 |

**Retain visual initialization for the simulated circular blade.** Both image methods beat unchanged on every case. Continued beat no survey by 38, retaining 25 without the largest gain. It changed actions from static at ticks 30, 26, 24 and 30. Against static the net gains were two per rig, but after excluding its best case the total was −2. The extra online update failed its criterion. The survey, narrow correction, assumed response form and table experience work together. No simple coefficient or cold joint inverse control here identifies the unique value of table learning.

| Seconds to termination or cap | High − | High + | Shifted − | Shifted + |
|---|---:|---:|---:|---:|
| Continued | 5.72 rim or underside | 5.55 drop | 6 cap | 6 cap |
| Static | 4.08 drop | 5.88 rim or underside | 5.53 drop | 6 cap |
| No survey, continued | 1.77 rim or underside | 4.17 drop | 2 drop | 2.27 drop |
| Unchanged | 1.75 rim or underside | 1.70 rim or underside | 1.40 rim or underside | 1.62 drop |
| Stationary | 1.35 drop | .93 rim or underside | 1.08 drop | 1.35 drop |

The earlier encoder readings separated from stationary before first contact in three of four surveyed cases. Leads were undetected, 29.2, 37.5 and 4.2 ms. Worst continued motor p99 was 3.26 ms. The full rendering loop exceeded real time. No powered validation or verified clearance. [CL556](../cl556_plane_check/README.md) identifies a serious reason to avoid relying on a round silhouette on hardware.

Run `python -m scripts.continual.native_batch roll_memory 0 3` with CL524 settings then `python -m scripts.continual.roll_memory_score`. Repeat with slots 1 and 2 and score with `--full`. All 20 tapes passed native event replay, masked command verification and comparison of observation prefixes through the first action difference. Primary, 356.27 worker CPU seconds.
