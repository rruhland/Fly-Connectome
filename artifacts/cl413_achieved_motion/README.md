# CL413 · Prior table practice taught the arm useful feedback

[Plan](PROTOCOL.md) · [Learner](../../scripts/continual/achieved_motion.py) · [Games](../../scripts/continual/achieved_games.py) · [Audit](../../scripts/continual/achieved_score.py) · [Tests](../../tests/test_achieved_motion.py) · [Results](results.json)

Given an earlier command, each following encoder reading answers a question. What position and speed did that command help to achieve after this many cycles? Treat those achieved states as goals for the earlier action. Use up to 32 horizons from all movements including faults. The [GCSL buffer](https://github.com/dibyaghosh/gcsl/blob/master/gcsl/algo/buffer.py#L78-L121) samples states and future goals within a trajectory. This implementation consumes all newly available pairs, pools the five axes and maintains sufficient statistics for ridge regression at each horizon. No backpropagation, replay queue, reward filtering, simulator contacts or planning in the feedback learner.

Features are displacement from the issued reference divided by remaining time, requested final velocity, encoder deviation from the reference, and current velocity. Units are joint steps per cycle or joint steps. A constant-speed prior is shared by all learned players. The readout interpolates between adjacent horizons and clips the five rates. Outside two to 32 ticks it extrapolates the supplied position at the supplied terminal velocity to the supported boundary. New feedback changes the action within the same movement. The online and frozen actions first differed at tick 80 of the first game, 14 ticks after the request.

**Assistance.** The existing table observer, incoming cue, direction rule, target calculation and outbound recovery remain. All four roles get the same method of computing the median joint posture, rate and deadline over five CL386 requests. Fixed uses the CL311 feedback rule on this median goal. Training uses the first 46 available cycles per cue from CL346's source games, 70 movements on 32 starts including recovery actions. These recordings came from an assisted player. The initial model absorbed 315,620 overlapping axis and horizon pairs. They are highly correlated. Online had 413,495 pairs at the end. Counts in the game log are pair totals published after updates. Its first request field starts at zero before the first call. Cold starts with the same prior and no practiced pairs. All learner statistics persist across games. Within a game only active movement windows provide new labels.

| Ordinary native physics on 16 CL407 starts | Openings | Later legal / offered | Returns | Median | Best | First / second eight |
|---|---:|---:|---:|---:|---:|---:|
| Prior practice + online | 13 | 12 / 25 | 25 | 2 | 5 | 15 / 10 |
| Prior practice frozen | 13 | 11 / 24 | 24 | 1.5 | 5 | 12 / 12 |
| Cold online | 3 | 2 / 5 | 5 | 0 | 2 | 3 / 2 |
| Fixed | 13 | 16 / 29 | 29 | 2 | 4 | 18 / 11 |

**Acquisition passed, continual improvement failed.** Ten opening saves over cold and none lost. Online and frozen both missed the same three openings as fixed. Against frozen, online gained three in the first half and lost two in the second. Excluding its best pair gives −2. The online arm's losses include three balls hitting the gripper camera bracket, barrel or foot. The frozen arm lost ten to own-half bounces. Different responses earn different incoming balls. These figures do not isolate a causal effect on any particular later offer. Development roster only. No qualification.

The common motor was used [immediately under new wrist-only conditions](../cl414_achieved_drop/README.md). Independent table runs reissued all commands and verified native game outcomes. Active online controller median .187 ms and p99 4.88 ms over 1,273 calls with no 60 Hz misses. Camera plus controller missed 507 of 4,298 periods under load. No hardware inference claim.

Under CL161 settings run `python -m scripts.continual.native_batch achieved_games 0 1 2 3`, repeat with slots 4–7 for independent replay, then run `python -m scripts.continual.achieved_score`. Games and replay took 97.19 and 156.16 s elapsed, respectively, 519.97 worker CPU seconds including practice. The primary designed the shared policy and ran both tasks.
