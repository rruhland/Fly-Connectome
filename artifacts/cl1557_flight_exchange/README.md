# CL1557 · Separate the effect of a different material from the effect of new actions

[Protocol](PROTOCOL.md) · [Reissue](../../scripts/continual/flight_exchange.py) · [Scoring](../../scripts/continual/flight_exchange_score.py) · [Results](results.json) · [Tests](../../tests/test_flight_exchange.py)

**With no extra lateral update, the combined surface gave four more powered hits than fixed .62 in active play. One net hit appeared when only the law changed on the original tapes, three more with the changed history.** The decomposition depends on order. Exchange the history first and all 24 fixed-law scores tie, then changing the law adds four. [CL1560](../cl1560_exchange_credit/README.md) tests which of these hits required body learning.

## Replay every [CL1555](../cl1555_flight_switch/README.md) release under four laws

Reconstruct 96 complete motions including their initial state, preparation, residual vibration and granted or denied starts. Reissue each under constant .62, speed dependence alone, radial recoil alone and the combination. Follow [CL1549](../cl1549_impact_law/README.md) with one calibration per law shared across all launches, .62 at 2 m/s and the face center. Compare each tape with holding the command just before activation through the rest of the trial. The reference can be stationary while the mechanics move. Score before the recorded expiry only, starting from contact two at over 50 mm/s lift and at least 45 mm rise.

Entries are total powered hits / drops with a powered pair among 24 releases. No triples. Ordinary totals are issued vs held for the law that generated that history.

| Lateral lesson | History | Fixed | Speed | Recoil | Combined | Ordinary |
|---|---|---:|---:|---:|---:|---:|
| Zero | Fixed | 20 / 0 | 27 / 8 | 14 / 0 | 21 / 3 | 82 vs 78 |
| Zero | Combined | 20 / 0 | 27 / 8 | 14 / 0 | 24 / 6 | 88 vs 106 |
| Updating | Fixed | 20 / 0 | 27 / 6 | 14 / 0 | 22 / 2 | 82 vs 80 |
| Updating | Combined | 20 / 0 | 28 / 7 | 15 / 0 | 23 / 3 | 90 vs 89 |

Holding earned zero powered hits in all 384 cases. It can produce more ordinary contacts than playing. Reversing the surface on zero fixed motions displaced 155503 and 155511, adding pairs on 155501, 155506 and 155531. On the combined law, changing from fixed history to combined history earned an extra powered third strike on the following releases.

| Release | Third rise, fixed → combined history (mm) | Paddle speed (mm/s) |
|---|---:|---:|
| 155502 | 44.3 → 46.4 | 211 → 239 |
| 155505 | 42.0 → 51.5 | 58 → 149 |
| 155530 | 44.3 → 55.2 | 76 → 170 |

All occurred before the earlier expiry. Four first releases together scored five, and the four last scored five on either history under the combined law. At 35/40/45/50/55 mm the zero player's combined scores were 28/27/21/19/16 on fixed history and 28/27/24/21/17 on combined history. The difference at 45 mm vanishes at 40. The updating player earned one such extra pair on 155502. For 155515 its 43.9 mm second rise in fixed play became a powered hit by changing the law alone. Material uncertainty matters as much as these small controller differences.

These are post hoc mechanical comparisons. Exchanging the history includes preparation, body state, activation, observations behind the issued commands and expiration. Replayed commands cannot respond to changed observations. No material identification or learning advantage follows. All matched histories reproduced measured positions to within 3e−14 degrees and contact histories to within 1e−13 in native units, including the two missed grants per arm per panel. The independent grader agreed with every original powered, ordinary and threshold score.

Run `python -m scripts.continual.flight_exchange G` for G from 0 to 3, then `python -m scripts.continual.flight_exchange_score` in a disposable checkout with [CL1555](../cl1555_flight_switch/README.md) present and generated CL1557 outputs absent. CPU 93.70 seconds generation and 1.95 scoring including children. Simulation only.
