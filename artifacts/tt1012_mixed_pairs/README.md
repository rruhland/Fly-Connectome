# How often paired practice supplies a direction

[Method](protocol.json) · [Decisions](summary.json) · [Implementation](../../scripts/experimental/tt1012_mixed_pairs.py)

[TT1011](../tt1011_opposite_credit/README.md) needs different awards on two signs of the same change to learn its orientation. TT992 fell below its transfer threshold, so there was no matching TT969 matrix. Apply the identical learner separately to TT992 target changes and TT1000 contact changes. Train on games 0–11 of the historical TT957 roster and use games 12–23 for sequential training and scoring. Each step chooses before taking the current awards. These reuse some of TT1011's approaches.

| Intervention | Opposite awards among selected pairs | Changed first choice vs frozen | New first wins / new first misses on original faults |
|---|---:|---:|---:|
| Right | 13/28 | 16 | 2 / 1 |
| Low | 4/13 | 4 | 0 / 0 |
| Pitch | 10/58 | 5 | 0 / 0 |
| TT992 target | 11/29 | 24 | 0 / 2 |
| TT1000 contact | 14/58 | 43 | 0 / 1 |

Both new panels missed the tests for direct use and faster practice. On target changes the learner paid 22 cost units against 20.86 random and saved no direct misses for three spoiled wins. On contact changes the comparison was 20 against 19.90 with zero saves and two losses. Eight of nine contact misses were reachable across the ten changes, but only two first choices recovered the shot before the decision to abstain. This separates limited credit from an absence of possible actions.

All 13 low decisions of the carried policy used the identical coefficients as TT959. Its earlier 216 source probes sufficed to find that movement. This gives no evidence of subsequent adaptation.

Run `python -m scripts.experimental.tt1012_mixed_pairs run`.
