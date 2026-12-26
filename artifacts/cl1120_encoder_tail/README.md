# CL1120 · Encoder corrections failed on recorded reversals

[Protocol](PROTOCOL.md) · [Learner and scorer](../../scripts/continual/encoder_tail.py) · [Results](results.json) · [Tests](../../tests/test_encoder_tail.py)

On the [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) records, a fresh position discrepancy and the last two displacement errors gave little help anticipating subsequent lift. The same feedback appeared useful in [CL1096](../cl1096_drifting_desk/README.md) simulation.

| Estimated vertical speed error, mm/s | Windows | Command model | Carry correction | Clear each offer |
|---|---:|---:|---:|---:|
| Real, first activation | 56 | 27.45 | 32.98 | 32.98 |
| Real, later activations | 392 | 26.58 | 26.44 | 28.86 |
| Real, held commands | 60 | 20.54 | 24.44 | 24.90 |
| Real, measured reversal | 17 | 28.46 | 29.14 | 41.94 |
| Simulated, later | 1,288 | 18.65 | 17.41 | 18.23 |
| Simulated, measured reversal | 248 | 15.67 | 14.40 | 15.28 |

For each of the first 14 reads per activation, predict the residual on each of four successive intervals. Fit separate ridge models from completed measurements, preserving the CL1072 joint response learner in all roles. Keep the command model fixed at the forecast origin for each target. Only scoring and the later training label account for commands subsequently issued. A held prefix has no changes through that interval. Reversal requires opposite vertical speeds each at least 50 mm/s in magnitude at origin and evaluation. Overlapping windows are dependent. Only three simulated windows had no command changes. A constant 30 Hz lever approximation measures joint-induced vertical speed and omits blade motion and bus timing variation.

Reject as an action correction. Hardware recordings were already examined, with no new trials. Run `python -m scripts.continual.encoder_tail`. CPU 1.71 s.
