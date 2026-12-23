# CL702 · Keep observing before activation and learn when a joint will move

[Plan](PROTOCOL.md) · [Trial code](../../scripts/continual/observe_first.cjs) · [Full panel](results.json) · [Reduced apparatus and assumptions](../cl701_delayed_contacts/README.md)

**Keep the timing mechanism for a harder test.** The CL694 table motor with retained observations and an online estimate of time lost per joint achieved two consecutive active contacts on 15/16 synthetic offers, three on 14. A common two-exchange advance achieved 10 and 9. Swapping the estimated shoulder and elbow times achieved 4 and 2. All 16 used a fresh table prior with zero practice on these bodies. There are only four release seeds repeated across four bodies.

| Variant | Write ms | Motion ms | Active first | First two | First three | All active |
|---|---:|---:|---:|---:|---:|---:|
| CL701 speed gate | 183 | 263 | 6 | 0 | 0 | 7 |
| Passive | – | – | 0 | 0 | 0 | 0 |
| Restart, no advance | 183 | 263 | 6 | 0 | 0 | 7 |
| Restart, fixed | 217 | 383 | 7 | 7 | 6 | 50 |
| Restart, online | 217 | 383 | 7 | 7 | 7 | 56 |
| Restart, swapped | 217 | 383 | 7 | 7 | 5 | 46 |
| Retain, no advance | 150 | 240 | 12 | 0 | 0 | 12 |
| Retain, fixed | 117 | 200 | 16 | 10 | 9 | 57 |
| Retain, online | 117 | 200 | 16 | 15 | 14 | 67 |
| Retain, swapped | 117 | 200 | 16 | 4 | 2 | 42 |

Each alternative saw its own recomputed views. The main comparison beat fixed by 5 pairs with zero displaced successes, retaining 4 without the best gain. Against swapped, 11 gained and none lost. The normalized CL696 family produced 7/8 vs 6/8 fixed and 2/8 swapped. The rate-limited family produced 8/8 vs 4/8 and 2/8. Motion in the table means a measured encoder difference of 0.17°. The simulated paddle can move at lower amplitudes earlier.

**The run still ends badly.** With retained observations and online advance the longest active opening was six. Fifteen of sixteen eventually lost the ball off the face. None settled back at the start. Mean absolute rise error against 16 cm was 7.72 cm across contacts. The goal of sustained centered play with automatic readiness remains open.

## What the mechanism learns

The registered camera observer retained two earlier ball packets while movement was gated. It used them to initialize the flight estimate when the release condition was met. No command was sent retrospectively. This advanced the first write by 33 ms and doubled active first hits for the unadvanced controller, without producing a pair on its own.

Instead of adding a velocity lead to the position request, use [CL700's estimator](../cl700_execution_memory/README.md) to query the existing table joint response at the remaining time **after** subtracting the delay of each axis. Apply the same shift to the expiry of the request. Start with a common two-exchange delay prior, then use shortfall after acknowledged writes. Hold all other motion learning constant. The one-frame camera latency and learned table response remain supplied. Each drop starts independently. This is within-drop adaptation. It does not establish retention across drops, skills or real environments.

## Guard and limits

A newly supplied binocular fingertip landmark let the controller estimate the resting ball-to-hand offset. Require more than 12 mm relative descent as well as the speed gate. In 20 three-second non-drop tests, 60 simulated seconds per gate, the speed-only detector issued 12 false writes across constant fast, accelerating and missing-hand carries. The new cue issued zero. Both accepted 16/16 releases, with eight seconds of aggregate initial waiting and no premature writes per variant. The negative trials exercised the common gate on the unadvanced controller. A correctly associated finger landmark is a substantial assumption. There are no fingers, clutter or ball detector errors in the rendering. No hardware safety conclusion.

The active criterion uses 10 mm/s upward motion and at least 45 mm rise. One second contact cleared that speed by only about 0.01 mm/s. Exploratory rescoring the first two at 20, 30 and 50 mm/s yielded 12, 7 and 3 for online vs 7, 2 and 0 for fixed. Neither speed nor height alone identifies the work done by a real paddle. In CL701 the face pose is interpolated linearly between 30 Hz simulated encoder positions. This smooths the timing of a write over its entire exchange, possibly attributing motion too early. Challenge this with causal substep dynamics before relying on the gains.

```sh
node scripts/continual/observe_first.cjs | diff - artifacts/cl702_observe_first/results.json
```

Full V8 recomputation including the table donor matched the cached-prior run exactly. CL701 results reproduced unchanged after adding optional observation and action hooks. Tests covered retained packets, lack of hand evidence and axis-specific delay updates. Node loading and native simulation are still unavailable. No hardware, private data or live policy changes.
