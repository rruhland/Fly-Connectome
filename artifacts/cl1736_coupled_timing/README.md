# CL1736 · Calibration and timing combined on the earlier setups

**Three powers gained without displacing a win, all on later attempts.** This replicated CL1735's aggregate on the same four simulated setups with camera and actuator feedback. The combination qualified for [a separate test on new setups](../cl1737_timing_transfer/README.md).

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/coupled_timing.cjs) · [Experiment](../../scripts/continual/coupled_timing.py) · [Reconstruction](../../scripts/continual/coupled_timing_score.py) · [Results](results.json) · [Tests](../../tests/test_coupled_timing.py)

Use the [CL1726](../cl1726_adaptive_level/README.md) original and adaptive players unchanged. Render timing alone and in combination with calibration. The [CL1735](../cl1735_local_timing/README.md) fit reads the current preparation's measured response. The [CL1725](../cl1725_preparation_effect/README.md) estimate of optical drift's sensitivity to posture adjusts the next preparation. All players update the common motor from their own encoders. Prior practice includes bouncing. Each setup has six drops and an inactive hold. The transient response changes after two drops and returns after four. No hidden launch or actuator labels enter the motor.

| Player | Powers 45 / 50 mm | Reach 1 / 2 / 3 | Median | By setup | Full measured / issued rapid turns |
|---|---:|---:|---:|---|---:|
| Original | 36 / 34 | 23 / 10 / 3 | 1 | 9 / 8 / 8 / 11 | 34 / 23 |
| Calibration | 36 / 33 | 22 / 13 / 1 | 2 | 10 / 6 / 9 / 11 | 31 / 26 |
| Timing | 34 / 34 | 23 / 8 / 3 | 1 | 8 / 8 / 7 / 11 | 27 / 16 |
| Combined | 39 / 38 | 23 / 12 / 4 | 1.5 | 10 / 8 / 9 / 12 | 30 / 23 |

First offers earned 1 / 1 / 1 / 3 for every player. No fours or false starts on 16 holds. The combined gains were 172603, 172624 and 172632. At 50 mm the gains were 172605, 172611, 172624 and 172632. Mean absolute resting tilt on the 20 later drops fell 1.188° → .536°. First physical outgoing drift fell 55.6 → 37.2 mm/s. Measured speed fell 19.56 → 18.57°/s, jerk per speed rose 469 → 481 s⁻². Peak travel after expiry rose 2.93° → 3.20°. Fewer quick turns alone do not establish smoother control. No promotion.

[Reconstructing the actual commands](../cl1741_timing_margin/README.md) found differences from the fixed-recording prediction on nine combined drops. The minimum total was one lower than the earlier forecast. Independently recovered the interpolation, public response statistic, encoder updates, observation age cap and all 802 combined decisions with a learned rate. Reissued all four controllers, checked actuator histories and expiry. The verifier bounds any pre-forecast legacy movement separately.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) with the original CL1726 and CL1735 data. From the repo root with generated CL1736 outputs absent, run the following. Recorded generation and verification 388.75 CPU s.

```sh
for g in 0 1 2 3
do
  .venv/bin/python -m scripts.continual.coupled_timing "$g" clock
  .venv/bin/python -m scripts.continual.coupled_timing "$g" both
  .venv/bin/python -m scripts.continual.coupled_timing_score "$g"
done
.venv/bin/python -m scripts.continual.coupled_timing_score
.venv/bin/python -m pytest -q tests/test_coupled_timing.py
```
