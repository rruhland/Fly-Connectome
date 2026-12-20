# CL665 · Retain a sighting when depth is lost

[Protocol](PROTOCOL.md) · [Implementation](../../scripts/continual/visible_gap.py) · [Audit](../../scripts/continual/visible_gap_score.py) · [Results](results.json) · [Tests](../../tests/test_middle_wrist.py)

Keep the shifted stereo clock and all camera captures of [CL664](../cl664_middle_wrist/README.md). When triangulation fails after acquisition, a visible ball in the latest external frame supplies a fresh sighting. There is no extension to the 100 ms stale vision stop. The original expiry accounting still conservatively ages each packet from the earliest external exposure. Keep separate track segments on any change between stereo and single view. In **keep**, use monocular presence only for continuity, so learned body updates continue and the prior request can run to its ordinary deadline. In **use**, also allow a separate run of three monocular measurements to revise the incoming cue after the first stereo forecast. The public tag distinguishes the sources. No target for outgoing velocity, centering or rise. The flight estimate here still uses fixed gravity.

| Controller | Normal first pair | Total | First pair absent | Total |
|---|---|---:|---|---:|
| CL644 stationary | 3, 2, 2, 3 | 10 | 3, 2, 2, 3 | 10 |
| CL662 fixed gravity | 6, 3, 13, 8 | 30 | 6, 2, 2, 10 | 20 |
| CL664 stereo only | 3, 3, 4, 4 | 14 | 3, 2, 2, 3 | 10 |
| Keep | 7, 5, 4, 7 | 23 | 6, 3, 12, 9 | 30 |
| Use | 5, 5, 4, 7 | 21 | 6, 3, 11, 9 | 29 |

Every command through cycle 15 matched CL664. Both variants retained the earlier visible movement and remained active through the first two contacts in every run. One keep run later expired at cycle 170. The largest gain with the initial pair absent came on just one release. Normal scores missed the required 24. Stop both variants. The higher pooled keep total of 53 versus 50 for CL662 is not sufficient evidence of improvement. Reusing four simulated starts for two schedules gives no independent confirmation. This isolates a sensing effect with the same adaptive arm. There is no evidence here that online updates improved the motor skill.

The verifier reissued every command with the current write's encoder masked, checked mode tags, compared initial actions and measured encoder divergence against stationary. Simulation replays used the native contact witness. Even-cycle motor p99 ranged from 1.93 to 7.02 ms across both variants under concurrent load. All rendered simulation cycles exceeded 16.67 ms. Simulated timing assumes timely image processing and cannot establish real-time operation on hardware. Camera and safety checks for the original schedule do not qualify this new stream. No physical access.

With the same private simulation profile run `python -m scripts.continual.native_batch visible_gap 0 1 2 3`, then `python -m scripts.continual.visible_gap_score`. Primary implementation and verification, 206.25 CPU seconds.
