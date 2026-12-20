# CL670 · Conditional covariance gained two legal shots and lost three stable ones

[Protocol](PROTOCOL.md) · [Policy](../../scripts/continual/joint_conditioning.py) · [Verification](../../scripts/continual/joint_conditioning_score.py) · [Evidence](results.json) · [Tests](../../tests/test_motion_frame.py)

The [DFKI probabilistic movement primitive implementation](https://github.com/dfki-ric/movement_primitives/blob/702a1e77e0c0df618bf54abd78fb855bc19b7f7a/movement_primitives/promp.py#L110-L161) applies a covariance correction to a learned weight distribution upon observing a position. It cites [Paraschos et al. (2013)](https://papers.nips.cc/paper/2013/file/e53a0a2978c28872a4505bdb51db06dc-Paper.pdf). We read the source implementation. The paper PDF was inaccessible. Here the conditioned quantity is an outcome relative to other attempts on the same input. The readout changes the present joint command. No movement generator was added.

Take eight CL636 histories per cue and align the time before forecast to 32 intervals. Center observed reference displacement, tracking offset, velocity, command and legal award within each cue. Only 37 of 70 cues have both successes and failures. At a new arrival weight these distributions by public cue similarity. On each cycle condition on the 15 measured deviations from expected arm state and estimate the covariance of action and award after removing the contribution explained by those deviations. Use the resulting gain times the difference between desired and predicted legal bit. Leave the original feedback in place, including after the forecast. This is a local linear association with heavily correlated data. No unobserved outcome is available to the actor.

| CL510 matched decisions | Legal | Stable | Saved vs original | Displaced |
|---|---:|---:|---:|---:|
| Original CL640 | 60 | 52 | 0 | 0 |
| Conditioned | 62 | 49 | 2 | 0 |
| Reversed | 63 | 54 | 4 | 1 |
| Rotated outcomes | 61 | 53 | 1 | 0 |
| Outcome without conditioning on movement | 57 | 47 | 2 | 5 |
| Rolling comparison | 69 | 64 | 10 | 1 |

All 93 command histories changed. Nominal gains were one in each half. Reversal outperformed the proposed correction, and fewer legal shots survived ±1 mm shifts. Stop this readout. Reissued all commands using only the public record and reproduced both control branches. Run `python -m scripts.continual.native_batch joint_conditioning 0 1 2 3` then `python -m scripts.continual.joint_conditioning_score`. Primary, 83.55 CPU seconds.
