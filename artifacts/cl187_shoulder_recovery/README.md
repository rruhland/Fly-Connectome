# CL187 · Preparing for the high ball displaced 18 deep wins

[Protocol](PROTOCOL.md) · [Native trial](../../scripts/continual/shoulder_recovery.py) · [Timing and scoring](../../scripts/continual/shoulder_recovery_score.py) · [Results](results.json)

Change just the shoulder after the previous public award. Command it toward −.30 rad until the existing early cue, then reissue the CL186 teacher targets on high shots or restore the requested original joint path on deep controls at normal slew limits. The simulation replay preserved every prior event and matched the incoming ball position, velocity and spin at the perturbation cut. None of the 28 preparations ended a point early.

| Group | Original | New recovery |
|---|---:|---:|
| High arrivals with contact | 0 / 7 | 3 / 7 |
| High legal | 0 / 7 | 0 / 7 |
| Deep contact | 21 / 21 | 13 / 21 |
| Deep legal and both endpoints | 21 / 21 | 3 / 21 |
| Deep legal across all nine offsets | 19 / 21 | 3 / 21 |

Across 66 high movement trials there were eight new contacts. None had positive racket-center velocity along the forward-facing normal. Four sent the ball forward. The median shoulder angle at the 14-control cut moved from −1.539 to −.663 rad in the high group and from −1.729 to −1.227 in deep controls. All 21 controls had originally succeeded at nominal height and both endpoints. This test isolates the effect of a posture intervention on the old movements. It does not measure the best possible deep stroke from the new posture.

**The two recovery paths diverge before the current camera cue.** Reconstruct the original reference from all prior commands. With the normal shoulder command rate limit, the latest switch from stock that could match the new reference at cue time was 21 controls earlier on all seven high cases (350 ms). Twice this deadline preceded rival contact. In the reverse direction, the latest switch from the new recovery that could restore the stock reference by ordinary onset was 2–13 controls before the cue, median nine. These are optimistic deadlines for matching a reference, ignoring physical tracking lag. They are neither deadlines for returning a ball by other means nor proof that a classifier would succeed.

Reject this recovery. The next test should check the movement geometry that produced the apparent need to choose between two very different postures. All 366 native branches plus preparation took 147.32 worker CPU seconds excluding imports. Verify with `python -m scripts.continual.shoulder_recovery_score`. The shoulder_recovery module regenerates missing trial shards.
