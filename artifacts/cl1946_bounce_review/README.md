# CL1946 · Does the approach to Ready change the opening stroke?

27 December 2026 · External recordings and a proposed simulation test. No new arm or game trials.

**Test whether the last approach to Ready changes how much of the first dip reaches the paddle.** [CL1939](../cl1939_directional_response/README.md) tied the settled gains across directions. [CL1941](../cl1941_ready_information/README.md) reset the response after 12 quiet reads. A joint that settles at different points inside a band of tracking error could retain a physical benefit from preparation even with memory erased. This could change travel where [CL1942](../cl1942_opening_memory/PROTOCOL.md) had little room to change saturated commands.

## Independent check on another SO-101

In hujunhan’s [S1a](https://github.com/hujunhan/so101-calib/blob/cb7899ebc79106f4c9041c9c30e3b9ed3e41dc9f/results/s1/README.md#L6-L36) records, match two equal signed steps within each file, joint and magnitude. The two files cover one posture, three pitch joints, both directions and 0.5°, 1° and 1.5° steps at 30 Hz. Rank each pair by **previous target minus resting encoder position**, projected onto the new command direction. Compare travel in that direction after the write. Count differences within ±0.13° as ties.

| Time | Larger starting error led / tied / trailed | Median extra travel |
|---|---:|---:|
| 66.7 ms | 26 / 10 / 0 | 0.264° |
| 100 ms | 28 / 8 / 0 | 0.352° |
| 133.3 ms | 28 / 8 / 0 | 0.440° |

At 100 ms the smallest steps gave only 6 / 6 / 0 and 0.132°. The larger steps exceed the bounce motor’s eight-count single-write limit. **Sequence order perfectly confounds the result.** Choosing the earlier positive and later negative step picks the same member of all 36 pairs. Starting targets also differ. These are repeated measures on one arm.

The same author’s [16-pose study](https://github.com/hujunhan/so101-calib/blob/cb7899ebc79106f4c9041c9c30e3b9ed3e41dc9f/results/s1/README.md#L66-L119) measured opposite approaches to common targets. Their load and approach model trained without payload reduced elbow RMS error from 0.91° to 0.21° with 99.7 g added. That is a static result. Separately, [a no-load STS3215-C001 bench test](https://github.com/chrisking1981/so101-bam-pendulum/blob/f47880a38f1ba9d846ca56b6efaa4bedc15ddfba/measurements/C001/README.md#L62-L71) reports 53 vs 22 ms to reach 0.2° under different motion profiles for a 90° step. Keep delay as a competing explanation. Neither source calibrates this paddle or warrants a settings change.

## One development test

1. In simulation, counterbalance [CL1941’s equal-effort opposite preparations](../cl1941_ready_information/PROTOCOL.md) before the same Ready target. Cross persistent and zero rest bands with nominal and delayed startup and wave on/off. Hold 12 or 30 reads. Erase memory, lock optical timing and replay identical legal opening writes. Separate initial offset from **incremental** three-read travel and upward blade speed at the first eligible impact. Include a pure static-offset control with identical subsequent displacement. Stop if only starting geometry moves or if the advantage vanishes across [CL1945’s ±10 ms timing range](../cl1945_startup_capacity/PROTOCOL.md).
2. On separate practice, learn a bounded direct joint rate readout using the current settled error alongside [CL1944’s](../cl1944_rate_distill/PROTOCOL.md) previous-drop response. Keep actual reference and encoder in the same coordinates. Abstain if unavailable. Compare both fixed approaches, previous response alone, erased and reversed current evidence, and frozen updates with identical preparation. No hidden band, impact or material labels in play.
3. Use four new [CL1938-style](../cl1938_steady_sessions/README.md) setups × six offers × two materials with responsive cameras, changes and restoration. Require ≥2 extra soft 45 mm openings over each baseline on the 24 soft offers, positive after removing any setup. Preserve ordinary openings and pairs, both 45/50 mm timing floors and holds. Count inactive drops. Require no increase in issued or measured rapid turns, normalized jerk or 500 ms tail travel at speeds within 5%, including preparation. Report first drops separately. If a fixed approach ties, credit preparation alone. Gains confined to an assumed rest band require independent physical evidence.

<details>
<summary>Reproduce the descriptive comparison</summary>

Use NumPy with the original [first](https://github.com/hujunhan/so101-calib/blob/cb7899ebc79106f4c9041c9c30e3b9ed3e41dc9f/results/s1/servo_20261106_184915.npz) and [second](https://github.com/hujunhan/so101-calib/blob/cb7899ebc79106f4c9041c9c30e3b9ed3e41dc9f/results/s1/servo_20261106_185955_p32.npz) archives. The resting estimate and travel baseline use disjoint samples.

```python
import numpy as np

def contrast(z, dt=0.100):
    differences = []
    for i, j in enumerate(("shoulder_lift/", "elbow_flex/", "wrist_flex/"), 1):
        t, q = z[j+"t_dense"], np.rad2deg(z[j+"q_dense"][:, i])
        sent, c = z[j+"t_sent"], np.rad2deg(z[j+"q_cmd"][:, i])
        groups = {}
        for kind, start, _, step in z[j+"segments"]:
            if kind != 1:
                continue
            k, s = int(start), np.sign(step)
            u = sent[k]
            x = s * (c[k-1] - np.median(q[(t >= u-.1) & (t < u-.05)]))
            y = s * (q[t < u+dt][-1] - q[t < u][-1])
            groups.setdefault(step, []).append((x, y))
        for step, ((x1, y1), (x2, y2)) in groups.items():
            assert (x1-x2)*step > 0
            differences.append(np.sign(x1-x2) * (y1-y2))
    return np.array(differences)

files = ("servo_20261106_184915.npz", "servo_20261106_185955_p32.npz")
for dt in (2/30, .100, 4/30):
    d = np.concatenate([contrast(np.load(f, allow_pickle=False), dt) for f in files])
    print(dt, np.median(d), sum(d > .13), sum(abs(d) <= .13), sum(d < -.13))
```

</details>
