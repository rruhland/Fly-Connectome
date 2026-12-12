# Can a movement teach which part of the paddle it used?

Use the 960 TT742 code examples. At cue +10 combine the same public sight with the subsequent public encoders to estimate where the ball crossed the paddle. Median tangential offset was 29.65 mm. Translate the training ball position toward the center along the paddle plane at all eleven readings. A second option retains each original reading and appends achieved horizontal and vertical offsets as goals. Ask for zero offsets at execution. Compare a random permutation of the appended labels. The direct controller keeps the current camera observations, TT788 corrections and joint feedback.

The idea of using achieved outcomes comes from [Hindsight Experience Replay](https://arxiv.org/abs/1707.01495) and the [OpenAI Baselines sampler](https://github.com/openai/baselines/blob/master/baselines/her/her_sampler.py). Here the estimator is local affine regression on movement codes. The spatial translation assumes a nearby flight and does not guarantee a legal return.

| On 70 historical edge cases and 64 nearby wins | Nominal legal | Gained | Lost | Lost opening wins |
|---|---:|---:|---:|---:|
| TT788 | 95 | 0 | 0 | 0 |
| Translate | 99 | 14 | 10 | 1 |
| Add goals | 94 | 12 | 13 | 2 |
| Permuted goals | 80 | 8 | 23 | 4 |

Original rehearsal agreed with 123/134 actual results. **Stop both readouts.** Translation gained four net, half the required improvement. Hindsight selected the diagnostic subset using the ordinary movement. The changed movements used public camera history from cue onward with feedback on propagated encoders. No qualification or native replay. Analysis and rehearsal took 22.75 CPU seconds.

[Protocol](protocol.json) · [Grades and offsets](summary.json) · [Implementation](../../scripts/experimental/tt807_achieved_offset.py). Run `python -m scripts.experimental.tt807_achieved_offset run`.
