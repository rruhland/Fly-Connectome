# CL1162 · Would the camera observation arrive in time for the arm to respond?

[Protocol](PROTOCOL.md) · [Paired log reader](../../scripts/continual/camera_margin.py) · [Scoring](../../scripts/continual/camera_margin_score.py) · [Results](results.json) · [Tests](../../tests/test_drop_switch.py)

Review a directory containing matching `optical.csv` and `readings.csv` in the [Desk 65 format](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65). Without a path the tool uses the published Git object. It requires no motor connection. Read times must be on the same clock, relative to activation, with every nonnegative optical read matched to an actual motor read. Multiple frames can arrive at one read. A missing measurement displays as a question mark.

```sh
python -m scripts.continual.camera_margin
python -m scripts.continual.camera_margin path/to/export --lag-ms 40 --json
```

The first measured lift of at least 5 mm over the initial reading occurred at 99.37–100.35 ms on all eight archived R8 activations. Lift uses forward kinematics from joint readings. For each of the first three visible ball and paddle marks after the first low, subtract the mark's **read time**, an assumed capture lag and that activation's measured opening duration from the second low's host frame time. Positive means at least that much extra time on this comparison. Negative means a shortfall. One mark after the low can be enough to confirm a rise. Subsequent marks need only be visible. A confirmed low requires a later observation in the replay.

| Assumed lag | One mark | Two marks | Three marks |
|---|---:|---:|---:|
| 10 ms | 7/8 | 5/8 | 4/8 |
| 40 ms | 5/8 | 3/8 | 2/8 |
| 70 ms | 3/8 | 2/8 | 1/8 |

At 40 ms median margins were +20, −14 and −31 ms. Recording 51 gave −4, −37 and −71 ms. Recording 52 gave +82, +16 and −17 ms. Waiting for a detailed [CL1160](../cl1160_drift_split/README.md) estimate could consume the useful response time. Consider learning from that evidence for a future encounter while using earlier observations to adjust the current motion.

**History alone could mislead.** Estimate the margin from the prior median interval and prior median opening time. Across seven later trials absolute error was 67 ms vs 62 reusing the first and 57 reusing the last. On the second observation, the median overestimated time enough to predict a positive margin in three cases with a nonpositive measured comparison. Reject that predictor. The same lead assumption appears in both prediction and scoring, so absolute errors are unchanged across lag choices.

These logs include activated attempts only. This comparison does not measure the true exposure time, physical impacts, a second stroke's response latency or an arm's ability to move safely. It cannot authorize an earlier release. The 40 ± 30 ms range follows the original Desk 65 analysis. No commands changed.

Run `python -m scripts.continual.camera_margin_score` to regenerate the paired analysis. Python CPU 0.01 seconds.
