# CL903 · Real practice helped most in the first few encoder readings

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/feedback_state.py) · [Evaluation](../../scripts/continual/feedback_state_score.py) · [Results](results.json) · [Tests](../../tests/test_ready_response.py) · [Public recording](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv)

**Retain the command-only comparison.** On the first five intervals of recorded activation 51, a feedback model trained with ten earlier real activations predicted the next joint changes with .094° mean absolute error. One simulated calibration gave .155° and starting cold gave .211°. With further experience the difference shrank. Against the same real practice, feedback features improved the first five intervals on average but lost over the full recordings and on held commands.

## One prediction per exchange

Fit one eight-input ridge model for each pitch joint. On arrival of a new encoder read, update from the error on the previous exchange. Then predict the next signed change using the current and four preceding issued increments, previous reference minus current position, and two recent encoder differences. The command baseline uses eight issued increments instead, with the same initial impulse response and regularization. Both receive the same issued command at the same time. Only the evaluator uses the next encoder value. A hold means no change on any pitch target for the interval. Activation starts clear transient histories.

Use public Reactive 7 activations 41–50 in order, or the quiet simulated calibration from [CL902](../cl902_ready_response/README.md) alone. The simulation already incorporates Reactive 7 data. Score the eight familiar Reactive 8 activations 51–58 equally. The clocks vary, so these are exchange predictions. No new physical test. Each cell is absolute error in degrees averaged over three joints, then intervals within activation, then activations.

| Experience and update | All | First five | Holds |
|---|---:|---:|---:|
| Real, feedback updating | .0883 | .0786 | .0806 |
| Real, commands updating | .0869 | .0851 | .0783 |
| Real, feedback locked | .0896 | .0792 | .0809 |
| Real, feedback rotated between axes | .1107 | .1545 | .0824 |
| Simulated, feedback updating | .0914 | .0941 | .0871 |
| Simulated, commands updating | .0912 | .0951 | .0817 |
| Simulated, feedback locked | .1075 | .1328 | .0919 |
| Cold feedback with retention | .0934 | .1010 | .0873 |
| Cold commands with retention | .0929 | .1016 | .0813 |
| Cold feedback reset every attempt | .1139 | .1643 | .0933 |
| Repeat last measured change | .1272 | .1501 | .0886 |
| Assume stationary | .1335 | .2036 | .0977 |

After activation 51, keeping the earlier real practice beat locked on five of seven and cold updating on four of seven. After removing the best gain against cold, just .000084° of mean advantage remained. Earlier simulated practice lost four of seven against cold, even as it beat locked on all seven. No reliable advantage from adding the feedback features.

For the shoulder on 56 the earlier real practice yielded .0859° feedback versus .1046° command error on 12 held intervals. At interval 19 it still predicted +.8 encoder counts when the shoulder moved −1. It then predicted the negative direction on intervals 20–22. At interval 23 the shoulder reversed to +2 while the feedback model predicted −.4. A small average improvement cannot certify stopping.

## Matching simulated practice and play

Score the same models on CL902 cold play histories from permission through the end, with measured and target positions relative to their own initial references. Reset per drop with the corresponding calibration trajectory. Two releases lacked any activation. The four ordinary and six delayed activated releases yielded .0536° and .0626° errors for feedback versus .0490° and .0522° using commands. Without calibration the command fit gave .0540° and .0608°. These improvements in forecast accuracy coexist with weaker through-fourth counts in CL902. This test measures no effect on physical actions.

Run `python -m scripts.continual.feedback_state_score` with the pinned public Git object and CL902 dependencies. Recorded Python CPU .94 s excluding Node.
