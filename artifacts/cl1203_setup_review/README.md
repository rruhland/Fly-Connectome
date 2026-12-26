# CL1203 · Review a local setup and resume motion learning

[Setup guide](../../docs/reconstruction/BOUNCE_CHECKS.md) · [Protocol](PROTOCOL.md) · [Tool](../../scripts/continual/setup_review.py) · [Replay](../../scripts/continual/setup_review_score.py) · [Results](results.json) · [Tests](../../tests/test_setup_review.py)

One offline command accepts a still of the external view, folders of both held views, or recorded encoder and command data. With motion data it predicts before updating, remembers at most 512 recent examples, clears transient state on each new activation and optionally saves to a new local file. No motor or camera connection.

Replayed 18 published Desk 65 activations with a save after 50 and reload before 51. All 395 interval forecasts matched the chronological [CL1202](../cl1202_error_transfer/README.md) reference within 1e−12. The 382 linear updates left the same model as [CL1194](../cl1194_arm_profile/README.md).

| Activations 51–58 | Mean absolute error across three axes | First five intervals per activation |
|---|---:|---:|
| Carried linear model | .08688° | .09002° |
| Plus recent movement corrections | .07079° | .05643° |

There were 197 evaluation intervals. The corrected predictor called two of six abrupt turns with one false alarm. It missed all three on holds. **Lower average prediction error cannot establish reduced jitter.**

With the example buffer full, 413 repeated public readings took .175 ms median, .714 ms p99 and 1.15 ms maximum per update and forecast on this host. Median during growth was .101 ms. This excludes images, logs, safety processing and device communication.

Run `python -m scripts.continual.setup_review_score` after CL1202 with the published Git object `aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/readings.csv` locally available. Python CPU .62 s.
