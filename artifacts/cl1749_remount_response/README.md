# CL1749 · Returning to an old grip

**Carrying camera registration across grips worked for calibration. The best calibrated player scored 30 powers against the original's 31.** Keep the existing player.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/remount_response.py) · [Verification](../../scripts/continual/remount_response_score.py) · [Results](results.json) · [Tests](../../tests/test_remount_response.py) · [Hashes](files.sha256) · [By phase](phases.json)

Use four new simulated histories with initially unknown grip, remount after two offers and restoration after four. A 99 mm lever changes camera geometry with grip. Each pair sees opposite signs of release spin. Two histories change actuator response with the grip, two retain it. Every player gets its own images. All 20 unlaunched holds stayed inactive and all first command and contact traces matched. No grip identity, phase or labels reach the controller.

The three tilt columns are mean absolute errors in degrees. The first two use eight attempts each. The third uses the first attempt after each switch in either direction. Drift uses all 20 later offers. See [CL1748](../cl1748_posture_play/README.md) for scoring.

| Calibration | Changed | Restored | First after switch | First drift mm/s | Powers 45 / 50 mm | Reach 1 / 2 / 3 | Measured / issued rapid turns |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | .701 | .914 | .836 | 73.9 | 31 / 31 | 20 / 9 / 2 | 17 / 19 |
| Drift | .315 | .502 | .435 | 79.0 | 29 / 28 | 19 / 9 / 1 | 24 / 25 |
| Absolute grip | 1.011 | .529 | .761 | 68.4 | 33 / 32 | 20 / 10 / 3 | 20 / 22 |
| Wrist, first evidence | .398 | .408 | .418 | 71.3 | 31 / 31 | 19 / 9 / 3 | 19 / 22 |
| Wrist, updating | .431 | .290 | .334 | 68.0 | 30 / 30 | 19 / 9 / 2 | 19 / 20 |

Learning throughout helped most when returning to the first grip. On the changed grip, drift had less tilt and more sideways departure overall. The updating wrist model lost a pair on 174912 and the repeat on 174914. It gained repeats on 174906 and 174922. Absolute memory also lost the pair but gained one on 174930. Its 33 powers came with more rapid turns. The [timing test](../cl1754_observer_margin/README.md) leaves the three camera-based corrections tied at 27 / 26.

At matched times original vs updating measured speed was 19.50 vs 19.27°/s and jerk per speed 471 vs 468 s⁻². Both peaked near 3.01° of travel after expiry. All 24 original releases remain in scoring. The runs used 860.06 CPU s.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
for g in 0 1 2 3
do
  for actor in prior adapt absolute once learn
  do
    .venv/bin/python -m scripts.continual.remount_response "$g" "$actor"
  done
  .venv/bin/python -m scripts.continual.remount_response_score "$g"
done
.venv/bin/python -m scripts.continual.remount_response_score
.venv/bin/python -m pytest -q tests/test_remount_response.py
```
