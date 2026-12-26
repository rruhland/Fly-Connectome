# CL1218 · One folder, separate arm and camera memories

[Usage](../../docs/reconstruction/BOUNCE_CHECKS.md) · [Protocol](PROTOCOL.md) · [Local command](../../scripts/continual/offline_ready.py) · [Replay](../../scripts/continual/offline_ready_score.py) · [Results](results.json) · [Tests](../../tests/test_offline_ready.py)

`python -m scripts.continual.offline_ready path/to/export --save session.json` reads saved pictures, optical.csv or readings.csv. Use `--resume session.json` on a later export. Use `--new-view` to keep the arm memory but clear the timing history. The command reads local files and cannot interact with devices. A changed view is selected manually. A change in camera orientation, lens or ball can invalidate past estimates. Each initial timing guess and subsequent adjustment appear alongside the observed second low. See the setup guide for details.

Replayed 41–50 of [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) for arm experience. After saving and resuming 51–54 and 55–58, both sets of predictions and the final saved profile matched an uninterrupted 51–58 run exactly. Resetting just camera memory at 55 reproduced the same arm predictions and gave the frozen timing on that first attempt.

- With 41–50 as arm history, next-read error on the final eight was .07079° with two of six abrupt turns predicted and one false call, matching [CL1208](../cl1208_arm_match/README.md).
- With no camera history, 51 gave 403 ms from activation to next visible low vs 303 observed. Across the seven later recorded activations, error fell from 44.5 ms frozen to 35.9 learned at activation. At the first visible rise it was 33.7 ms. Each timing matches the [CL1215](../cl1215_descent_clock/README.md) replay. The unusually short interval on 55 was still overestimated by 113 ms at activation.
- The profile includes movement history and activation fingerprints. It does not contain camera pictures. Keep it local. Earlier real data informed these comparisons. No new control, physical success, release or safety evidence.

Reproduce using `python -m scripts.continual.offline_ready_score` with the Desk 65 Git object. Python CPU .61 s.
