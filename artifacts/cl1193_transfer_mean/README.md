# CL1193 · Fresh uncertainty improved forecasts and lost a longer run

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/transfer_mean.py) · [Replay](../../scripts/continual/transfer_mean_score.py) · [Results](results.json) · [Tests for the transfer screen](../../tests/test_hand_prompt.py)

[CL1192](../cl1192_body_evidence/README.md) suggested retaining CL952's fitted mean and giving all axes fresh covariance 4I. Apply this to [CL1186](../cl1186_grip_pose_play/README.md) on four previously evaluated installations. Use the same calibration, two preparation intervals, motor limits and ongoing optical grip updates. Verify both preparations, the first differing command and dense reconstruction of every response update. Generic uses the same covariance with a simple delay kernel. Startup freezes the mean-transfer model after initial preparation.

| Motor learning | Hits on four first drops | Hits after grip changes / restoration | Powered seconds / pairs / triples | Total | Median / best |
|---|---:|---:|---:|---:|---:|
| Full transfer | 7 | 6 | 20 / 4 / 1 | 25 | 1 / 3 |
| Mean transfer | 5 | 6 | 21 / 3 / 0 | 24 | 1 / 2 |
| Generic | 6 | 6 | 21 / 4 / 0 | 25 | 1 / 2 |
| Mean transfer, freeze at startup | 6 | 3 | 16 / 3 / 1 | 20 | .5 / 3 |

Mean transfer gained 0, 2, 0 and 2 vs startup with five additional powered seconds, but lost the pair on 118402 and triple on 118419. It lost the same triple and pair 118410 against full, and pair 118428 vs generic. Matched rapid turns decreased from 2.52 to 2.37/s and jerk per speed from 730 to 700 vs full. Every condition achieved a powered second on all four first drops at the easier rebound levels, missed 118413 and 118415 later, and failed to earn any hit across eight .54 rebounds. Four inactive holds and no sustained preparation flags each. Keep the original. No evidence of additional skill transfer from the mean alone.

Run `python -m scripts.continual.native_batch transfer_mean 0 1 2 3` then `python -m scripts.continual.transfer_mean_score`. Python CPU 466.98 s generation and 142.33 s verification, excluding Node.
