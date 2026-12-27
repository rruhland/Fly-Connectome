# CL1748 · Leveling improved more consistently than bouncing

**Updating the wrist correction after each drop improved tilt over the initial calibration on both panels. The extra evidence earned no extra lifts over keeping the first measurements.**

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/posture_play.py) · [Verification](../../scripts/continual/posture_play_score.py) · [Earlier](earlier/results.json) · [Newer](newer/results.json) · [Tests](../../tests/test_posture_play.py) · [Hashes](files.sha256)

Each panel has four familiar simulated camera setups with six releases each and an inactive hold. The two new policies receive their own rendered detections and ordinary encoder feedback. The original and drift streams are reissued from CL1726 and CL1737. Only calibration memory differs. All continue to update their joint response estimates during play. Each first trace and contact list matched exactly. Every hold stayed inactive. Reconstruct the correction separately from public measurements and verify every decision, camera schedule and actuator receipt.

Tilt and first horizontal departure are mean absolute values over 20 later drops. Powers start with the second physical contact and require upward blade speed over 50 mm/s, sufficient height and contact before expiry. Include failed starts. Rapid turns cover the full movement.

| Setup and calibration | Tilt ° | Departure mm/s | Powers 45 / 50 mm | Reach 1 / 2 / 3 | Measured / issued rapid turns |
|---|---:|---:|---:|---:|---:|
| Earlier original | 1.188 | 55.6 | 36 / 34 | 23 / 10 / 3 | 34 / 23 |
| Earlier drift | .545 | 36.7 | 36 / 33 | 22 / 13 / 1 | 31 / 26 |
| Earlier first evidence | .532 | 41.0 | 35 / 33 | 22 / 11 / 2 | 32 / 25 |
| Earlier updating | .432 | 31.6 | 35 / 34 | 22 / 12 / 1 | 32 / 24 |
| Newer original | .705 | 67.0 | 26 / 25 | 19 / 6 / 1 | 20 / 19 |
| Newer drift | .595 | 63.9 | 27 / 26 | 20 / 6 / 1 | 19 / 19 |
| Newer first evidence | .384 | 57.2 | 28 / 27 | 20 / 6 / 2 | 21 / 23 |
| Newer updating | .322 | 57.7 | 28 / 27 | 20 / 6 / 2 | 20 / 19 |

The updating learner improved observed first drift from 53.4 to 30.7 mm/s earlier and 65.3 to 55.7 newer. Earlier it displaced the opening on 172611 and two third lifts, gaining two second lifts. Newer gains were a third lift on 173730 and an opening on 173731, both on the same setup. First evidence alone earned those two gains.

Matched measured speed and jerk per speed were 19.23°/s and 475 s⁻² earlier vs 19.11 and 490 updating. Peak travel after expiry rose from 2.93° to 3.02°. On the newer streams measured speed was 18.44°/s for both, jerk per speed 469 to 464 and peak travel 2.68° for both. Two unstarted offers remain in scoring and are omitted from the newer motion rates. Keep the existing player. Earlier and newer runs used 434.20 and 423.98 CPU s.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
for panel in earlier newer
do
  for g in 0 1 2 3
  do
    for actor in once learn
    do
      .venv/bin/python -m scripts.continual.posture_play "$panel" "$g" "$actor"
    done
    .venv/bin/python -m scripts.continual.posture_play_score "$panel" "$g"
  done
  .venv/bin/python -m scripts.continual.posture_play_score "$panel"
done
.venv/bin/python -m pytest -q tests/test_posture_play.py
```
