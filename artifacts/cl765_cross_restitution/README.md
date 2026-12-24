# CL765 · Higher restitution preserved all seven extra pairs with the low-rebound commands

[Evaluator](../../scripts/continual/cross_restitution.py) · [Results](results.json) · [Tests](../../tests/test_cross_restitution.py)

**The fourth strike depended on which commands followed the rebound.** In [CL762](../cl762_rebound_switch/README.md), increasing restitution after the passive first bounce added seven active second–third pairs and nine uninterrupted runs from second through fourth. Replaying the .70 arm motion with .84 restitution recovered exactly the same seven additional pairs, one rigid and six flexible. Through fourth it gained five runs and displaced five. With .84 physics, switching from the .70 to the .84 command history then gained ten through fourth and lost one. With .70 physics that command switch lost six through fourth and one pair, with no gains.

| Source commands | Restitution from second | All contacts | Active | Active in 140–180 mm | Pairs | Through fourth | Median third surface speed, mm/s | Open |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| .70 | .70 | 166 | 43 | 0 | 13 | 6 | 127 | 1 |
| .70 | .84 | 126 | 50 | 6 | 20 | 6 | 208 | 1 |
| .84 | .70 | 153 | 33 | 0 | 12 | 0 | 92 | 0 |
| .84 | .84 | 153 | 82 | 17 | 20 | 15 | 206 | 12 |

Each row covers the same twelve releases on both blades, scored at exactly 2.000 s. All reached a third contact. Active means upward normal surface speed above 50 mm/s and a rise of at least 45 mm measured from impact. The target count includes only active hits. [CL763](../cl763_switch_ends/README.md) follows the original open runs to completion.

## Why the two-second counts differ

[The original loop](../../scripts/continual/long_offer.py) includes the read at 2.000 s, then [integrates](../../scripts/continual/flexible_desk.py) its 30 Hz interval through 61/30 s. Save a copy of the contact list before advancing this read. Filtering on collision time alone misses changes to the rise of a ball already in flight. The file records both cutoffs as `exact` and `inclusive`. The following are all changes in counts.

| Original trajectory | Metric | 2.000 s | 61/30 s | Affected releases and contacts |
|---|---|---:|---:|---|
| [CL759](../cl759_tool_prior/README.md) drift | Active in band | 2 | 3 | 75903 flex, sixth rise from 136 to 152 mm |
| CL759 online | All contacts | 140 | 141 | 75907 rigid, passive eighth at 2.027 s |
| CL759 broken | Active | 51 | 52 | 75907 flex, seventh rise from 26 to 56 mm |
| CL762 .84 | Active | 82 | 85 | 75901 and 75905 rigid, seventh, and 75912 flex, sixth |

The three new [CL761](../cl761_common_lift/README.md) arms had unchanged counts. Its reused drift comparison has the CL759 correction. Both cutoffs give identical pair, through-fourth and open counts in all 12 conditions. All final-interval changes in rise, including those without a scoring change, are in `last_interval`.

## What this replay isolates

This is an exploratory retrospective check. Verify all twelve source file hashes and the roster, then reissue the original observations, including stop timing, to each original policy. Check every output against the log and reproduce every original collision, rise and terminal status on all 240 trials. For CL762 apply each sequence of arm poses to both collision laws. Verify the same passive first hit and the same second contact time, surface speed, radius and height. In the results, the first number in each crossed condition identifies the source of the commands and the second identifies the replay physics.

Crossed worlds provide no feedback to the controller. A new trajectory inherits the old history's commands and permission even after the ball changes course. This diagnostic isolates the contribution of the recorded motion to simulated outcomes. It cannot distinguish changes in visual feedback, estimated response or other controller state as the cause of a better command history. There were no new releases, learning comparisons or physical tests.

Use the CL759 environment. The successful replay used 44.28 Python worker CPU seconds excluding Node and exploratory checks.

```sh
python -m scripts.continual.cross_restitution
python -m pytest -q tests/test_cross_restitution.py
```
