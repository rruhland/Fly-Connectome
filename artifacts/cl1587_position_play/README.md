# CL1587 · The motion advantage depended on the release

[Protocol](PROTOCOL.md) · [Generator](../../scripts/continual/position_play.py) · [Joint control](../../scripts/continual/position_play.cjs) · [Replay](../../scripts/continual/position_play_score.py) · [Results](results.json) · [Tests](../../tests/test_position_play.py)

**Reject a general replacement.** With live simulated cameras the position motor tied the baseline on all 16 inward drops and reduced both rapid measured reversals and peak settling. It lost three hits on 24 mixed drops, where rapid measured reversals increased despite a fall in issued reversals. One real-time use of memory helped relative to resetting the added input. It failed to beat fixed practice.

## Decision and controls

Restore [CL1583](../cl1583_position_motor/README.md)'s readout without refitting. At the first optical revision, lock the estimate of actuator response alongside the revised approach, speed and reference. Compute positions and rates on every read. Keep active vision, pan, roll, braking, travel, permission, expiry and learning. The locked pitch head cannot use another camera revision or an improved estimate of joint response until the next attempt. Each arm issues its own movements throughout. The base retains the existing rate control alone.

Vary only the new pitch head's response input. Carry uses the latest profile across starts, reset uses a separate profile initialized each drop and updated through this read, and fixed uses the initial response. All other body updates and ordinary early movement remain active in every condition. Within each history the initial carry and reset attempts were identical. Verify the exact shared first prefix of each variant, all exposure times, active encoder updates, joint references and commands including the tighter limit at transition, optical calibration, holds and mechanical receipts.

## Mixed drops

Replay all [CL1570](../cl1570_settle_credit/README.md) starts, independently signed spin, lateral reversals and changing .62/.84 material. Original base included. Active use on 21/24 each. Three missed activations each. First drops scored 0, 1, 0, 1 throughout.

| Player | Powered / scoring drops | Pairs / triples | Ordinary | Rapid turns issued / measured | Measured speed, °/s | Median / peak settling, ° |
|---|---:|---:|---:|---:|---:|---:|
| Base | 23 / 18 | 4 / 1 | 81 | 47 / 13 | 17.62 | .884 / 2.284 |
| Carry | 20 / 15 | 4 / 1 | 85 | 40 / 18 | 16.55 | .654 / 2.550 |
| Fixed | 20 / 15 | 5 / 0 | 86 | 34 / 26 | 16.50 | .603 / 2.565 |
| Reset | 19 / 15 | 4 / 0 | 90 | 36 / 19 | 16.62 | .662 / 2.550 |

Consecutive powered hits start at contact two, requiring >50 mm/s upward speed and ≥45 mm rise before expiry. All medians one. No fours or eights. Carry preserved baseline first attempts but lost a pair on 157005 when second-contact lift fell from 105 to 46 mm/s. Timing and face movement both matter. On 157021 rise went from 45.6 to 44.5 mm. On 157030 the baseline had barely retained a second contact at 75.8 mm radius, and carry lost it. Only 157024 improved against base (1 → 2). Measured jerk per speed differed little (542 → 541 s⁻²). Common active windows totaled 17.93 s.

The entire advantage of carry over reset came from 157020 (3 vs 2). They issued the same commands through read 9, then differed by two shoulder counts and one elbow count at read 10. The effect disappears without installation 2. Fixed retained a second strike that carry missed on 157012. [CL1591](../cl1591_arm_tolerance/README.md) tests whether the commands would still produce their scores under changed joint response.

## Inward drops and limits

On all [CL1546](../cl1546_desk_span/README.md) stamp-locked inward releases with .46/.69, carry and base scored nine, five scoring drops, four pairs and no triples. Median zero. Both had 0, 0, 0, 2 on first drops and activated on all 16. Ordinary contacts fell 54 → 52. Rapid turns fell 19 → 14 issued and 9 → 7 measured over 11.37 s. Measured speed decreased from 18.35 to 17.70°/s and jerk per speed from 503 to 489 s⁻². Peak settling decreased 2.472 → 1.616°, but the median increased .466 → .703°.

Use common windows within each panel. Settling sums four measured increments where every condition had enough readings, 18 mixed and 16 inward. The separate CL1583 measurement interval is longer. No active holds, grants outside the permitted envelope or post-expiry writes. Preparation can differ before the ball is released, even during a hold. The results field changed counts these shifts too. Use reads for actual invocation of the new head.

With new outputs absent, run `python -m scripts.continual.position_play G K` for all pairs G and K in 0–3, then `python -m scripts.continual.position_play_score`. The CL1570 and CL1546 archived references must be present. Generation 479.05 and verification 44.53 CPU seconds. No new physical evidence or independent qualification.
