# CL1515 · A motor adjustment failed across arms

[Protocol](PROTOCOL.md) · [Practice](../../scripts/continual/flight_balance.py) · [Results](fit.json) · [Tests](../../tests/test_flight_balance.py)

**Reject the new readout.** It preserved every opening and lost eight of thirteen pairs on the other installations. Removing only the shoulder versus wrist adjustment brought the pairs back to thirteen. Removing the previous rise or replacing signed lateral speed with zero left the five pairs unchanged.

Use a learned common movement on the three pitch joints and an independent shoulder versus wrist adjustment. Both depend on the first optical correction, velocity along the handle estimated then, and how high the last visible rebound from contact two went. Neutral on first use. In practice a population search learned 32 coefficients without gradients or online planning. The added step is limited to three counts per axis before the existing request bounds and position ceilings. No change before the first optical correction. Two cases without a usable intervention window keep their original motion.

| Practice or screen | Powered ≥1 / ≥2 / ≥3 with CL1442 | Learned | No previous rise | Reversed rise | No lateral speed | Common only |
|---|---|---|---|---|---|---|
| Practice, 32 | 18 / 7 / 4 | 18 / 7 / 6 | 18 / 7 / 4 | 17 / 6 / 3 | 18 / 6 / 4 | 18 / 7 / 5 |
| Other rooms, 32 | 20 / 13 / 4 | 20 / 5 / 1 | 20 / 5 / 1 | 20 / 5 / 0 | 20 / 5 / 1 | 20 / 13 / 2 |

Counts are consecutive powered hits from contact two. Groups 0 and 2 supplied practice and 1 and 3 supplied the screen. Each group uses the same eight releases on two surface panels. The two splits also exchange shoulder and elbow response. Seven of the lost pairs were on livelier surfaces. Screening mean squared change in pitch increment fell 15.26 → 13.54 counts² but that cannot compensate for the performance loss.

The zero adjustment reproduced all 64 issued tapes exactly. Across 192 archived branches and 529 contacts, worst physics error was 2.30e−13 or less. The original observations, expiry, learned body, previous rise and other joint motion were replayed despite the altered movement. These are teaching diagnostics. [CL1518](../cl1518_early_drive/README.md) changes the conditioning and starts at the earliest existing permission.

Run `python -m scripts.continual.flight_balance` with the output absent.
