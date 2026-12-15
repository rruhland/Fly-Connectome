# CL198 · A high-shot cue before the ball crosses the net

[Plan](PROTOCOL.md) · [Public detection and grading](../../scripts/continual/far_cue.py) · [All deliveries](results.json)

After receiving credit, require five consecutive incoming camera estimates. If a bounce before the −1.53 m plane predicts arrival above 1.10 m, begin preparation. The earlier cue uses the same ballistic approximation for upward and downward travel before the bounce. The normal decision starts when the incoming ball reaches y ≤ .15. No triggers preceded opponent contact or occurred without a delivery. The idea came from inspecting the same records. The first two rows reproduce the exploratory counts, and the last row reuses the second roster with a different arm.

| Player, 32 starts each | Openings | Replies | Flagged | High losses flagged | Deep wins exposed | Other wins exposed | Median extra controls |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL152 central | 27 | 61/62 | 20 | 12/19 | 0/12 | 8 | 17 |
| CL163 stock | 28 | 57/57 | 20 | 10/17 | 0/10 | 9 | 15 |
| CL163 pan | 28 | 65/65 | 19 | 10/17 | 0/13 | 8 | 15 |

The median lead is 250–283 ms. Early and ordinary onset estimates agreed on wide vs central in 19/20 and 20/20 flagged main cases. Median absolute lateral difference was 14 and 15 mm, but height differed by 82 and 109 mm. Use the early timing for preparation, keeping a new optical estimate at onset.

Median consecutive changes in CL152 and CL163 stock respectively were .263/.197 m lateral, .221/.341 m depth, .82/.65 m/s departure speed, 8.87/8.81 degrees direction, 1.18/1.05 m/s vertical speed and 25.2/22.7 rad/s spin vector. The CL152 opponent miss led to an uncredited replacement serve and another paid arm return. CL163 stock on 12087 used request choice 2 with no logged preview certificate, a wide-defense delivery returned by the arm. All other deliveries used index zero with a preview certificate. Neither the combined 118/119 nor the logged previews verify 99% reliability across the physically reachable area.

The timing gate passed. It gives no evidence of improved play until the changed commands are tested. Recount with `python -m scripts.continual.far_cue`. CPU .88 s excluding imports.
