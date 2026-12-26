# CL1434 · More rebound created more pairs, and the online player still lost the third hit

[Protocol](PROTOCOL.md) · [Physics change](../../scripts/continual/lively_surface.py) · [Scorer](../../scripts/continual/lively_surface_score.py) · [Results](results.json) · [Tests](../../tests/test_lively_surface.py)

**The same online player went from 24 to 33 powered hits and from seven to thirteen pairs.** Every opening drop scored. Across the 32 releases the frozen arm profile also scored 33, including the only triple. A stronger rebound helped both players. The test failed its sustained-play screen for online control. Median one in all new conditions.

Replay the [CL1420](../cl1420_as_placed/README.md) offerings with .565 → .760 and .680 → .840 rebound. The same grip, placement, cameras, timing, spin, release and flex changes remain. Only the simulator sees those coefficients. Both players start with a joint response from table tennis and a motor with previous bounce practice. Both retain camera adaptation. The online condition also learns from its arm movements across drops. Count consecutive encounters from the second with upward paddle speed >50 mm/s and rise ≥45 mm.

| Arm response and surface | Powered hits by setup | First drops | Total | Drops with ≥1 / ≥2 / ≥3 |
|---|---|---|---:|---:|
| Online, original | 4, 2, 6, 12 | 1, 0, 0, 2 | 24 | 17 / 7 / 0 |
| Frozen, original | 5, 2, 3, 9 | 1, 0, 0, 2 | 19 | 15 / 4 / 0 |
| Online, livelier | 4, 6, 11, 12 | 1, 2, 1, 2 | 33 | 20 / 13 / 0 |
| Frozen, livelier | 4, 6, 11, 12 | 1, 2, 1, 2 | 33 | 20 / 12 / 1 |

- **Contact.** Median first rise with learning increased from 74 to 123 mm. The ball returned to the paddle a second time on 20 vs 26 drops. All 20 cleared both powered thresholds. The remaining 12 went off the edge. Of 13 pairs, five ended off the edge and eight had another contact with insufficient upward speed, including two also too low. Six had sufficient rise. For comparison, six of seven original pairs got another contact and all six fell short of the height requirement. The constraint changed.
- **Online learning.** Updating the response gained one hit on 142020 and two on 142033. It displaced one on each of 142025, 142030 and 142031. The longest frozen run fell from three to two. Before, during and after the rebound switch the totals were 14, 8, 11 online vs 14, 7, 12 frozen. Totals for both new players were unchanged across thresholds from 35 through 55 mm. Every drop activated and all four waits per player stayed inactive.
- **Motion.** Across 27.43 matched seconds, measured fast reversals were .437 vs .474 per second, jerk per speed 515 vs 522, and median measured travel in the 133 ms after commands 1.170° vs 1.191°. Issued fast reversals rose to .802 vs .437 and issued jerk per speed to 578 vs 540. The learning comparison offers no general motion improvement.
- **Cause to test.** The [readout](../../scripts/continual/next_flight.cjs) predicts one new period when its first revised horizon expires. That period is set once per drop. The learned follow-through can sometimes hit again, but it has no corresponding new forecast driving pitch on each subsequent flight. Separate lost lateral opportunities from a failure to recover lift. Compare earlier [CL1236](../cl1236_cue_play/README.md) timing results before trying a continuously renewed prediction.

Reconstruction checked every active pitch request, arm state and applied limit. Both players had exactly matching first drops per setup, including observations. Original and stronger surfaces agreed through first impact on initial time, speed, location radius and height. Scores use repeated development starts. The higher coefficients are a positive control for energy availability. No new hardware estimate, real play, release permission or change of motion limits follows.

Run `python -m scripts.continual.native_batch lively_surface 0 1 2 3`, repeat for slots 4–7, then `python -m scripts.continual.lively_surface_score vision` and repeat with frozen and without an argument. CPU 365.61 s generation and 84.00 s replay and scoring.
