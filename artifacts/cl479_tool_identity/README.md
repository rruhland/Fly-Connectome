# CL479 · When to reuse the table lesson

[Plan](PROTOCOL.md) · [Controller](../../scripts/continual/tool_identity.py) · [Checks](../../scripts/continual/tool_identity_score.py) · [Scores](results.json)

Use the attachment angle inferred from a single [table contact](../cl474_table_mount/README.md) and a new outside RGB image before release. If they agree, use both. A large discrepancy leaves the current image in charge. The controller translates the joint references and readings as in [CL476](../cl476_tool_coordinates/README.md). No assisted bounce target, preparation motion or previous drops. The initial stance, controller structure, calibrated cameras and red circular blade model are supplied. This is a test of one property across two different players.

Consecutive credited flights per first drop, six-second ceiling. Each pair shares its release, rig, dynamics and table experience.

| Rig and tool | Same-tool probability | Combined | Previous alone | Image alone | Combined frozen | Hold |
|---|---:|---:|---:|---:|---:|---:|
| High, keep +6.30° | .878 | 8 | 5 | 5 | 7 | 1 |
| High, replace with −2.98° | <1e−18 | 5 | 1 | 5 | 6 | 2 |
| Shifted, keep −6.30° | .867 | 5 | 5 | 4 | 6 | 1 |
| Shifted, replace with +2.12° | <1e−18 | 3 | 1 | 3 | 3 | 2 |

**Retain conditional reuse for testing.** On unchanged tools the first different writes against the image alone came at ticks 22 and 28. On replacement those tapes matched exactly. The probability uses assumed independent errors and equal odds. Both replacements caused unusually large, clear discrepancies. These four releases cannot establish how often to trust a new reading under noisy registration or subtle slip.

All 20 trials terminated before the cap. Recomputed writes matched and the evaluator reissued the tapes. Peak measured speeds for the combined learner reached 28.7°/s. Earlier table experience improved the result over the image alone. Ongoing inverse updates scored 21 against frozen 22. Reject a benefit from that second mechanism. Never use the simulated angle or missing-measurement fallback on hardware.

Use [CL460 settings](../cl460_six_seconds/README.md) including the local wrist profile. Run `python -m scripts.continual.native_batch tool_identity 0 1 2 3` then `python -m scripts.continual.tool_identity_score`. Primary, 300.29 worker CPU seconds.
