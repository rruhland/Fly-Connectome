# A live response and three mismatches with rehearsal

[TT1048](../tt1048_preparation_transfer/README.md) predicted two saves and two losses among triggered approaches whose unchanged drive received the correct award. Replaying all four altered movements under actual camera and joint feedback confirmed one save. Both predicted losses stayed wins. This selected sample cannot give a total effect over all triggered shots.

| TT969 prior game, leg | Launch | Original | TT1048 prediction | Live |
|---|---:|---|---|---|
| 12, 1 | 14643 | Fault | Legal | Legal |
| 14, 9 | 14476 | Legal | Fault | Legal |
| 15, 4 | 11641 | Fault | Legal | Fault |
| 21, 2 | 5473 | Legal | Fault | Legal |

Game and leg numbering start at zero. On each trial, restore the historical memory and rerun the original direct controller from launch. Verify every prefix command, the incoming observation, the pre-onset history and the current memory. At the selected public trigger add the six early changes from the [TT1047](../tt1047_early_posture/README.md) position and velocity rule. Keep refreshing the controller with live observations. A separate native reissue from the saved onset matched the incoming arrival, commands, event digest, award and duration on every branch. There was no test of later returns or CAD clearance.

[Plan](protocol.json) · [Outcomes](summary.json) · [Live implementation](../../scripts/experimental/tt1049_live_preparation.py) · Signed histories for [66](case-066.json.gz), [78](case-078.json.gz), [90](case-090.json.gz) and [125](case-125.json.gz).

## Three ways an intervention can diverge

1. **Command clipping.** On all four attempts the first disagreement was at +1, on joint four or five, with the same optical reading. The rehearsal added the preparation to the reconstructed drive and clipped once after encoder feedback. The deployed edit clips the baseline command first, then adds the change and clips again. Restoring that first limit reproduced all 24 preparation commands under the measured encoder histories within 1e−8. In a new isolated replay, all four joint trajectories through +6 then agreed to within 1e−14 radians. This fixed the predicted loss on 5473. With this change the rehearsal gave 31/45 on TT957 and 30/42 on the triggered TT969 agreements. These post hoc results remain below the transfer threshold.
2. **Continuation.** Supplying the actual first six drives still predicted a loss on 14476. The historical continuation first disagreed with the actual command at +10. Supplying live commands through +13 restored the win, with every longer supplied prefix also winning. The first camera difference appeared at +15. This diagnostic uses the later live answers.
3. **Motion at a joint limit.** On 11641 even supplying the actual first 32 drives predicted a legal return. Native replay ended on the floor. The second joint requested −0.8 at +10 with only −0.13 of normalized travel left. TT951 spread the available travel across eight physics substeps. A private variant applied the requested rate at every substep and clipped at the joint limit. On this recorded drive the largest precontact angle error dropped from 0.0075 to under 6e−15 radians, and the estimated outgoing velocity matched native to within 3e−14 m/s per component. This variant correctly scored all four supplied drives. It still disagreed with three original onset labels. [TT1105](../tt1105_replay_physics/README.md) tests contact continuity separately.

[Command comparison](saturation.json) · [Clipping audit](rates.json) · [Continuation audit](finish.json) · [Joint limits](limits.json) · [Tests](../../tests/test_tt1047_early_posture.py)

Run these modules from the repository root with the supplied protocols.

```sh
python -m scripts.experimental.tt1049_live_preparation run
python -m scripts.experimental.tt1049_saturation
python -m scripts.experimental.tt1049_rate_audit
python -m scripts.experimental.tt1049_finish_audit
python -m scripts.experimental.tt1049_joint_limits
```

The first command verifies saved tape digests and computes missing cases. The last four scripts isolate diagnostic effects on already inspected historical data. Earlier artifacts and the deployed controller were left unchanged.
