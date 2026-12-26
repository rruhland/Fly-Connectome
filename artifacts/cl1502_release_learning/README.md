# CL1502 · Learning the arm between gentle and spinning releases

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/release_learning.py) · [Audit](../../scripts/continual/release_learning_score.py) · [Tests](../../tests/test_release_learning.py) · [Results](results.json)

**Arm learning increased upward paddle speed on all four second drops but added no net hits.** Across 20 paired releases it saved one first powered success and displaced one longer run. Both changes happened on drop two. Omitting the most favorable installation left a loss of one. The preregistered screen failed. Keep the existing practiced player as a development baseline.

## A release change followed by a material change

Use four CL1420 camera and arm setups with fixed grips, new simulated releases, five drops per setup and one held ball. Alternate changes of release style (gentle vs spinning) on drops two and four and rebound (.62 vs .84) on drops three and five. Return to the original style and material on a new fifth release. Keep the actuator moving through holds and Ready. Score from the second collision, requiring >50 mm/s upward paddle speed and at least 45 mm rise on each consecutive hit.

| Arm response | Runs by installation, in drop order | Total | Median | Reaching 1 / 2 / 3 / 4 / 8 |
|---|---|---:|---:|---|
| Learned across drops | 11111, 11001, 11221, 01110 | 18 | 1 | 16 / 2 / 0 / 0 / 0 |
| Frozen table prior | 12111, 11001, 10221, 01110 | 18 | 1 | 15 / 3 / 0 / 0 / 0 |

All four first traces matched exactly. Both players earned 3, 4, 4, 4, 3 hits in successive rounds across setups. Both earned ten hits on ten gentle releases and eight on ten spinning releases. On lower rebound the comparison was 10 vs 9, on livelier 8 vs 9. Totals at 35, 40, 45, 50 and 55 mm were 19, 18, 18, 15, 15 learned vs 20, 20, 18, 15, 14 frozen. All 40 releases activated and all eight held controls stayed inactive. This small comparison isolates the contribution of arm updates under each switch. Other aspects of the launch and camera history varied, so it cannot isolate spin as the cause of a miss.

## The second drop after one ordinary movement

In all four setups, the first command difference on the second drop came 167 or 200 ms after release, with identical public inputs up to that decision. The first collision matched within every pair. The next contact showed a median **+56 mm/s** difference in upward paddle speed. Absolute outgoing speed along the handle also increased on three of four. These speeds are evaluator measurements. Commands differed on every later offer but no score changed after drop two. Subsequent comparisons include the effects of different earlier actions and observations.

Two installations began with a gentle drop and moved to a spinning release. Both score changes occurred on these two drops.

- **150220, .62 rebound.** Commands diverged at 167 ms. Contact one was at 187 ms. The updated arm reached the next contact at 224 mm/s vs 166 frozen. Rise increased from 44.617 to 48.925 mm, earning a hit at the 45 mm threshold. At 40 mm both scored it and at 50 mm neither did.
- **150202, .84 rebound.** Commands diverged at 200 ms and contact one was at 203 ms. The updated arm reached contact two at 231 mm/s vs 177 frozen. The ball rose 149 vs 139 mm, already well above threshold. Outgoing speed along the handle grew in magnitude from 200 to 280 mm/s. The updated arm lost the ball off the edge. Frozen got another powered hit 71 mm from center.

## Movement and camera coverage

Over 15.83 seconds of shared active timestamps at 30 Hz, the two arms had identical counts of measured turns. Mean measured jerk per speed rose slightly, missing the movement criterion. Issued motion showed a larger penalty. Use all five axes, averaging per-drop motion statistics and counting reversals over matched intervals.

| Movement | Speed (°/s) | Turns | Rapid turns | Jerk per speed (s⁻²) |
|---|---:|---:|---:|---:|
| Issued, learned | 27.67 | 251 | 38 | 630 |
| Issued, frozen | 29.44 | 253 | 36 | 585 |
| Measured, learned | 18.43 | 167 | 12 | 518 |
| Measured, frozen | 18.31 | 167 | 12 | 514 |

All 20 paired releases retained 133 ms of unchanged commands from the last active tick. Simulated arm travel during this interval had median / maximum of 1.224° / 1.915° learned vs 1.241° / 1.759° frozen. This is no physical safety test.

Only **one of eight** historical Desk 65 activations had a match on approach displacement, lateral shift, rise and interval under [CL1342](../cl1342_release_path/README.md) in either condition. Without approach displacement three matched. Both players supplied 16 usable simulated trajectories. Three showed inward approach then outward movement vs seven of eight in Desk 65. Better matching of observable launch paths would make the next transfer test more informative.

## Interpretation

The two competing outcomes arose from experience of a different release on the same arm. Spin, physical velocity and material were hidden from the player. The controller used the same practiced motor in both conditions and retained online visual processing. Only the updates to the carried arm response were disabled in frozen. There was no backpropagation. The two styles are plausible stresses motivated by earlier approach observations. No measurement of actual hand spin, physical play, new skill acquisition or table retention is implied.

## Reproduction

Run from a disposable checkout with generated CL1502 files absent, retaining the protocol. Use the project Python environment with OpenCV 4.12.0 and Node available. Source pins are relative to the repository root. Generation took 225.22 CPU seconds, total including the final audit 239.49 seconds (process and reaped children, excluding setup, development checks and unit tests). The audit checked 6,968 receipts. It reconstructs camera updates from stored detections, checks commands and authorization and reissues references in a continuous simulated actuator through all waits. It does not rerender images or independently grade collision physics.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for g in 0 1 2 3; do python -m scripts.continual.release_learning "$g"; done
python -m scripts.continual.release_learning_score
python -m pytest -q tests/test_release_learning.py
```
