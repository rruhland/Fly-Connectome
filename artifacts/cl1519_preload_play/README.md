# CL1519 · Earlier movement transferred poorly to fresh drops

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/response_preload_play.cjs) · [Simulation](../../scripts/continual/response_preload_play.py) · [Audit](../../scripts/continual/response_preload_play_score.py) · [Results](results.json) · [Tests](../../tests/test_response_preload.py)

**Keep CL1442 as the practiced reference.** Earlier preparation earned the only online triple but displaced all three original pairs on the weaker material. Freezing the table-derived arm response throughout the new motor produced more hits. The patches were evaluated in development simulation only. No changes to the launcher or hardware.

## What changed

Each player starts with the table-derived joint response and a trained bounce skill. The [new motor](../cl1518_early_drive/README.md) adjusts each public step as soon as permission opens. Cameras and permission remain live throughout. Each installation has six releases and a final held ball. New seeds, heights and velocity draws on familiar rigs. Alternate drift and spin toward the handle with gentler releases, staggering order. Change the simulated rebound coefficient after two attempts and restore it after another two. No setup labels or simulator feedback go to the motor. Hands, initial wrist view, mechanical return to Ready and inherited optical estimates all remain in the simulation. These are supervised starts.

| Arm response | First drops | .62 → .84 → .62 | Hits | ≥1 / ≥2 / ≥3 | Pairs on .62 / .84 |
|---|---|---|---:|---|---|
| CL1442 online | 2, 1, 1, 1 | 9, 9, 8 | 26 | 20 / 6 / 0 | 3 / 3 |
| Learned throughout | 1, 0, 1, 1 | 7, 10, 8 | 25 | 21 / 3 / 1 | 0 / 3 |
| Frozen throughout | 1, 0, 1, 1 | 7, 12, 8 | 27 | 20 / 6 / 1 | 2 / 4 |
| Initial response only in added term | 1, 0, 1, 1 | 7, 8, 7 | 22 | 19 / 3 / 0 | 1 / 2 |

All medians were one. From contact two, count consecutive upward speeds above 50 mm/s with ≥45 mm rise. Every player activated on all 24, none reached four or eight, no counted hits after expiry, no motion permission on the held controls. Each player saw 16 releases at .62 and eight at .84. All four histories continued within each player. The primary comparison gained on 151911, 151915 and 151922 and lost on 151901, 151910, 151929 and 151933. Two losses were on the first drop. Relative to the reference the new motor earned one more powered hit at 35 and 40 mm, one fewer at 45, three more at 50 and tied at 55. Retain the original threshold. Updating only part of the response gave the worst score. Relative to updating throughout, freezing throughout gained two hits on the livelier surface and tied after restoration. This panel supports no general benefit of adaptation.

## Motion and receipts

Measure all five joints on 19.37 seconds of shared activity, starting one reading before each common window. Jerk divided by speed is a mean over releases. Rapid reversals recur within three reads, ignoring speeds at or below 3°/s.

| Player | Measured RMS speed °/s | Measured jerk/speed | Measured reversals / rapid | Issued reversals / rapid | Issued jerk/speed | Median / max motion over 133 ms after final write ° |
|---|---:|---:|---|---|---:|---|
| CL1442 online | 17.72 | 542 | 204 / 16 | 317 / 52 | 659 | .633 / 2.390 |
| Learned | 17.00 | 473 | 141 / 18 | 231 / 38 | 662 | .168 / 2.097 |
| Frozen | 18.38 | 453 | 139 / 9 | 216 / 43 | 584 | .298 / 2.967 |
| Initial in added term | 17.78 | 461 | 157 / 20 | 223 / 42 | 657 | .256 / 2.354 |

The 22 comparable tails start at the last active exchange. Active speed and concurrent motion both declined on the new player. Measured reversals on pan, shoulder, elbow, wrist and roll went from 0, 63, 60, 62, 19 to 0, 42, 36, 47, 16. The [additional travel audit](../../scripts/continual/response_preload_bounds.py) found a cost missed by averages. Hard absolute and relative pitch limits of 34 counts and eight counts per step held throughout. At the ceiling, the final step could change more abruptly than the seven or four count request limit before clipping. [Events](bounds.json) occurred on 43 exchanges across 23 learned drops vs 37 across 18 base, 28 across 21 frozen and 50 across 23 partial. No physical smoothness or safety claim.

Independently reconstructed 2,578 active pitch decisions from public histories and replayed 16,256 mechanical receipts, including holds and preparation. The first drop matched exactly among the three new players, and their second observations matched until the first command difference. This verifies the recorded path conditional on the delivered optical data. [CL1521](../cl1521_preload_feedback/README.md) separately reconstructs base impacts and tests stale feedback. There is no table revisit or physical trial here.

From an empty output directory retaining the protocol, run `python -m scripts.continual.response_preload_play G` once for each G from 0 to 3 then modules `response_preload_play_score` and `response_preload_bounds` in the same package.

Before commit, trailing whitespace was removed in the CL1513 protocol and the CL1519 audit module. Dependent file hashes were refreshed with equality of all other result fields checked.
