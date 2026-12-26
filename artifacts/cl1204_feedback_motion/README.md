# CL1204 · The real and simulated arms favor different predictors

[Protocol](PROTOCOL.md) · [Model](../../scripts/continual/feedback_motion.py) · [Replay](../../scripts/continual/feedback_motion_score.py) · [Results](results.json) · [Tests](../../tests/test_feedback_motion.py)

A linear model can learn to use the last four measured changes per joint in addition to eight previous command increments. The joint fit starts from the simulated table prior with initially zero feedback coefficients. Each new measurement updates the fit with recursive least squares. Keep all three measured axes available to each joint. Also compare a single-axis version and duplicated command features. Each recording clears transient history. The frozen condition updates through the split and the fresh model starts there with the same available command and movement history.

| Later Desk 65 activations | Next-read MAE ° | Held MAE ° | 95th percentile ° | Abrupt turns caught / 6 | False calls |
|---|---:|---:|---:|---:|---:|
| Command history | .08688 | .06499 | .25160 | 1 | 0 |
| Duplicated commands | .08917 | .06755 | .25464 | 1 | 0 |
| Single-axis feedback | .08372 | .05946 | .24509 | 0 | 0 |
| All axes, fresh | .09335 | .07082 | .25663 | 1 | 0 |
| All axes, frozen | .08562 | .05878 | .23432 | 0 | 1 |
| All axes, updating | .08216 | .05675 | .23609 | 0 | 0 |
| [Earlier movement correction](../cl1203_setup_review/README.md) | .07079 | .04989 | .22923 | 2 | 1 |

No model predicted any of the three abrupt turns with unchanged targets. The all-axis feedback model had lower overall error than movement correction in the two simulation sets. On the later half of [guided](../cl1199_frame_play/README.md) play, .01899° vs .02066°. On [soft mounts](../cl1175_soft_mount/README.md), .01746° vs .01775°. It caught 13 of 35 and 10 of 28 turns respectively. Each simulated evaluation included only one abrupt turn during a hold. The simulated scores include still periods before release, and the simulated and actual command histories differ. These figures cannot measure the gap on matched actions.

Keep CL1203 for offline review. This study does not establish an advantage for closing the loop on either predictor.

Run `python -m scripts.continual.feedback_motion_score` with the historic Desk 65 Git object as in CL1203. Python CPU 6.26 s.
