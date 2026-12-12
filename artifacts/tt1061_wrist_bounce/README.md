# TT1061 · Wrist observations during bouncing

[WristWorld](../../scripts/experimental/tt1061_wrist_bounce.py) has the [TT1060](../tt1060_bounce_world/README.md) reset, observation, command and replay interface. Both modes retain the original TT20 opaque wrist board and its 124° vertical field of view from the TT905 robot. The later TT1051 table-tennis carrier points away from a ball over the level blade. [TT1062](../tt1062_bounce_optics/README.md) checks both mountings.

| View | Delivered RGB per control | Position estimate |
|---|---|---|
| `WristWorld(view="hybrid")` | Wrist and left, 384 × 288 each | TT1050 perspective correction to the two image centroids, then closest approach of the two rays |
| `WristWorld(view="wrist")` | Wrist only, 384 × 288 | Image area and centroid of the known 40 mm sphere |

Each tracker uses surveyed static lens and link dimensions with the current encoder angles. In the wrist-only case the renderer captures just that camera. There is no second-image fallback or depth input. Both modes reject clipped detections and require adjacent valid positions for velocity. High releases and balls near the edge of the frame can be missing.

The two images below show the synchronized views during the same stationary release, eleven controls after reset.

![Wrist view](../tt1062_bounce_optics/hybrid-wrist.png)
![Left camera](../tt1062_bounce_optics/hybrid-left.png)
