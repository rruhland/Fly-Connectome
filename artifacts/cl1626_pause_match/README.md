# CL1626 · Two-sided support in changed rooms

[Protocol](PROTOCOL.md) · [Check](../../scripts/continual/pause_match.py) · [Scenes](../../scripts/continual/pause_match_images.py) · [Scoring](../../scripts/continual/pause_match_score.py) · [Results](results.json) · [Tests](../../tests/test_pause_match.py)

**The new check kept all 13 timely CL1625 decisions on the 88 changed offers, but still had eight wrong cues.** Reject. Six came from a rendered substitute, one from a nearer overlay and one from hidden support. Even the original hidden error at 162407 reproduced and passed both high patches. That separate replay is excluded below. Requiring both scalar projections would have stopped that example.

| Observer on 32 genuine and 56 negative offers | Timely | Late | Wrong |
|---|---:|---:|---:|
| Ready alone | 24 | 0 | 61 |
| Independent research check | 11 | 8 | 6 |
| CL1625 with fixed color | 9 | 5 | 8 |
| CL1625 with learned color | 13 | 0 | 10 |
| Add a high patch on either chosen side alone, each | 13 | 0 | 9 |
| Both high patches | 13 | 0 | 8 |
| Both scalar projections | 12 | 0 | 8 |

Each of eight new rooms includes changed texture, gain, camera roll, grip appearance and a common stationary prefix for all eleven offers. Four also include an external image shift applied after decoding, up to 3 px horizontal and 1.5 px vertical. Two new conditions are a real release nudged down at .15 m/s and a replacement with 30 mm of additional displacement over 64 ms. The replacement can look much like a nudge. All eight lowerings triggered Ready too soon, counted among wrong signals. At the first [CL1625](../cl1625_release_window/README.md) candidate, compare each higher region to the original by mean pixel color distance. Require a match on each flank, then stop. All of this is passive.

The bilateral test caught four ordinary, four withdrawn and five nudged releases. Twelve were in the first four rooms, one in the last four. [CL1628](../cl1628_pause_shake/README.md) isolates the camera shift. Median lead was 30.9 ms, six retained a 30 Hz interval and none reached 50 ms. A cue before the nominal plane does not prove the arm could act.

**Timing correction.** The archived intersection fields combine first signals regardless of reacquisition. Use [CL1631](../cl1631_pause_timing/README.md) and [CL1633](../cl1633_support_regression/README.md) for signals within 80 ms in the same observed departure. Raw Ready plus research then gives 8 timely, 5 late and 6 wrong, down from 11, 8 and 6. Bilateral plus research still gives 7, 2 and 5.

Run `python -m scripts.continual.pause_match_images G` for G from 0 through 7 in the CL1616 environment, then `python -m scripts.continual.pause_match_score` in a copy without generated outputs. Recorded CPU 185.34 s.
