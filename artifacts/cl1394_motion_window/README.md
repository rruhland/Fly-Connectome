# CL1394 · Follow-through matters before the camera can confirm a return

[Protocol](PROTOCOL.md) · [Starts](starts.json) · [Results](results.json)

Reconstructed four development histories from CL1389 and four from CL1391 with and without pitch profile updates. Each panel has 32 offers, 31 active. The independent contact simulator matched 1,491 contacts over 372 branches to within 2e-13. The counterfactual branches keep the recorded non-pitch movements and expiry. Hidden collision time is used only to place a diagnostic intervention after the second impact. Powered hits start with the second contact and require upward blade speed above .05 m/s and at least 45 mm of rise consecutively.

| Panel and response | Original hits | Hold pitch | Delay recovery blend 3 cycles | Advance blend 3 cycles |
|---|---:|---:|---:|---:|
| CL1389 online | 29 | 21 | 29 | 23 |
| CL1389 frozen | 23 | 17 | 26 | 19 |
| CL1391 online | 25 | 23 | 25 | 23 |
| CL1391 frozen | 24 | 22 | 26 | 23 |

Among 44 powered second impacts with updates, just three had under eight encoder counts of average upward travel remaining. Holding pitch eliminated every pair and dropped mean third rise from 25.09 to 15.75 mm on CL1389 and 24.55 to 15.28 on CL1391, counting misses as zero in that subset. Of 32 third contacts only 12 had a visual revision two cycles ahead. Just one of seven fourth contacts after a powered pair had that lead. Test prediction from earlier observations.

Run `python -m scripts.continual.motion_window` and `python -m scripts.continual.motion_window_score`. CPU 171.84 s.
