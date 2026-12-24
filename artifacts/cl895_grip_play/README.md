# CL895 · Impact memory improved play with a tilted racket and spoiled the first game back

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/grip_play.py) · [Independent replay](../../scripts/continual/grip_play_replay.py) · [Scoring](../../scripts/continual/grip_play_score.py) · [Results](results.json) · [Tests](../../tests/test_grip_play.py)

**Keep the signal for further tests. The candidate missed its retention requirement.** Across 24 complete games with a changed grip, the adaptive player made 42 returns versus 13 and had five immediate failures versus 15. The gain appeared on both panels. The first game back with the normal grip cost a return on CL488 and four on CL523. The other ten restored games matched the control's streak lengths exactly. The pattern suggests a stale movement choice at the change. It provides little evidence about long-term forgetting.

## What changed during play

The arm used public camera tracks and joint readings to estimate how the ball's change in velocity aligned with the expected racket face. Practice paired three [CL370](../cl370_single_lesson/README.md) groups with three [CL894](../cl894_hidden_grip/README.md) action-effect groups by grip family. The median optical readings were .003, .110 and −.105 rad. The best respective movements used the base roll, a −.16 or a +.16 rad reference adjustment. That correspondence between practice groups was supplied. No test tilt, contact, velocity or change signal was supplied.

At each readable impact, recall the movement attached to the nearest prototype for the next shot. Retain it through missing observations. This can change the next movement during a rally and across an arm fault. The practice table stays fixed. Only the recalled movement and the ordinary CL486 optical revision state can change during these games. Both players used CL486's revision, direct five-joint commands and recovery. The frozen comparison always used the best movement pooled across practice. No planning teacher in play.

## Native development games

Use the 24 existing assessment starts in each of CL488 and CL523, preserving order. Six games normal, six at .20 rad roll, six at the opposite tilt, six normal, with negative first on CL523. Memory continues without any boundary cue. Opponent misses preserve the count and the next serve adds nothing. Historical openings were reused from CL894. No fresh qualification, public hardware trial or cross-skill claim.

| Panel and memory | Total returns | Median | Immediate failures | Changed grip returns | Restored returns |
|---|---:|---:|---:|---:|---:|
| CL488 frozen | 49 | 1 | 6 | 8 | 21 |
| CL488 adaptive | 69 | 3 | 2 | 29 | 20 |
| CL523 frozen | 28 | 1 | 11 | 5 | 9 |
| CL523 adaptive | 32 | 1 | 6 | 13 | 5 |
| Both frozen | 77 | 1 | 17 | 13 | 30 |
| Both adaptive | 101 | 2 | 8 | 42 | 25 |

## What explains the gain?

**A simple rule reproduced all 149 adaptive movement choices.** Start with zero correction, retain the last readable angular error and choose whichever of 0, +.16 or −.16 most nearly cancels that error. The post hoc check compared each choice before reading that shot and would have stopped at the first disagreement in each panel. This rule shares the same learned body geometry, perception and base motor. Impact feedback mattered here. The experiment cannot show an advantage for the learned mapping over this simpler rule.

A second post hoc test withheld observations from the frozen trajectories. Before each game, compare the recalled movement with the practice favorite for the true grip family. Keeping all visible outcomes matched the favorite for 42/48 games, including all 40 within-block repeats. Using wins alone or failures alone gave 36/48 each, reversing the association gave 24, and keeping the pooled movement gave 24. These are agreement counts under fixed histories. They do not establish how many live games would be won using selective feedback.

## Movement cost

Compare the first 20 observations from the first request on each tilted game, covering all five controlled joints. The sums below are averaged over 24 openings per player. A reversal requires both successive position differences to exceed .001 rad in magnitude and have opposite sign.

| Measure | Frozen | Adaptive |
|---|---:|---:|
| Encoder travel, rad | 1.216 | 1.233 |
| Absolute second differences of encoders, summed rad | .1702 | .1759 |
| Absolute second differences of references, summed rad | .0883 | .0938 |
| Reversals per opening window | .083 | .125 |

The extra roll slightly increased motion cost. These short opening windows omit recovery and do not verify smoothness on hardware. A future test should change more than one physical variable and require evidence beyond cancellation of a single measured angle. A pre-contact view of the tool may help on the first shot after a change.

## Verification

Uninterrupted replay from public observations reproduced every command across all block boundaries. All 30,433 steps also passed an independent physics replay checking encoders, serves, events, placements, contacts and counts. The first six frozen games on each panel exactly matched historical camera, action and event records. The opponent answered 100 of 101 legal adaptive returns and 75 of 77 frozen. The small reused panels do not establish opponent coverage or reply reliability.

The 20 tilted games after each block's first game yielded 39 versus 11 returns. On the six first games after changes including restoration, the adaptive player made four returns versus eight frozen. Across all 48 starts it improved 15 streaks, shortened two and tied 31. Removing each player's longest run leaves totals of 95 versus 71.

Run the modules below with CL486's simulation dependencies and cached rally data in a disposable checkout. Recorded CPU 836.99 s for the successful games, replay and scoring, excluding compilation and setup retries.

```sh
python -m scripts.continual.native_batch grip_play 0 1 2 3
python -m scripts.continual.native_batch grip_play_replay 0 1 2 3
python -m scripts.continual.grip_play_score
```
