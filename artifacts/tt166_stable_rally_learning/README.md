# Keep learning while protecting a successful sequence of movements

The controller used its first three genuinely paid movements immediately. It then continued to sense the ball and replan each joint, while keeping the same movement library visible for the rest of the point. Every subsequent paid movement still entered permanent memory and became available on the next point. All 48 matched games used the same initial trained bank and the continuous reactive opponent. [Protocol](protocol.json)

| When a new motor memory became available | Own / opponent | Median | Zero | Reached 5 | Reached 15 | Best |
|---|---:|---:|---:|---:|---:|---:|
| Immediately on every return | 247 / 294 | 3 | 9 | 21 | 5 | 18 |
| From the next game only | 223 / 270 | 2.5 | 12 | 19 | 3 | 28 |
| Immediately for first three, then next game | 272 / 319 | 3.5 | 11 | 23 | 5 | 20 |

Against immediate updates the new rule gained 25 total returns with 15 longer games, 14 shorter and 19 tied. The paired mean difference was +0.52 with an interval of −1.27 to +2.27. Two identical incoming balls paid only with immediate updates and none paid only with the new rule. Against full deferral, it rescued two identical arrivals and lost one. The rule improved aggregate return count while still missing more opening balls than immediate updates. Its long-rally count did not improve. It met the limited continuation gate. The actual trained checkpoint now plays a new 96-game course with the original camera. [Complete paired and stage results](results.json) · [48-game checkpoint](live.npz) · [Next assignments](../tt176_continued_rally_skill/protocol.json)
