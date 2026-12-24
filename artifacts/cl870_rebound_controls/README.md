# CL870 · Recent experience helped on repeats and cost wins on switches

[Protocol](PROTOCOL.md) · [Controls](../../scripts/continual/rebound_controls.py) · [Verification](../../scripts/continual/rebound_controls_score.py) · [Results](results.json) · [Tests](../../tests/test_rebound_controls.py)

**Stop latest-only carry.** Using the previous optical estimate improved the early score over the unchanged player in [CL869](../cl869_rebound_power/README.md). A constant weak-ball assumption matched it on 18 pairs and 12 runs through fourth overall. On the first drop after an unannounced change the prior can be misleading.

| Opening memory | 12 repeats, pair / fourth / active | 8 switches including restores | 24 total incl. first | Active near 16 cm | Live |
|---|---|---|---|---:|---:|
| None | 7 / 5 / 30 | 7 / 4 / 23 | 16 / 10 / 60 | 17 | 9 |
| Latest | 9 / 7 / 33 | 7 / 4 / 23 | 18 / 12 / 63 | 19 | 9 |
| Freeze first estimate | 8 / 6 / 32 | 7 / 5 / 28 | 17 / 12 / 67 | 19 | 10 |
| Reflect around .8 | 6 / 5 / 29 | 7 / 6 / 26 | 15 / 12 / 62 | 19 | 9 |
| Assume .72 | 9 / 5 / 31 | 7 / 6 / 28 | 18 / 12 / 66 | 17 | 8 |

Against the constant, recent memory gained a fourth on 86909 and 86912 during repeats. It displaced fourth on 86917 at the switch and 86913 at restoration. Across repeats its active gain vanished after excluding the best gain. Against no carry, two extra pairs on 86912 and 86923, three extra fourths on 86902, 86906 and 86912 and a lost fourth on 86913. Measured jerk per speed was 691 vs 693 and reversals per moving second 19.96 vs 19.90. Median excursion over 500 ms after nine common expiries was .077° vs .147°, total turns six vs nine.

Everything uses the same original inverse, position feedback, permissions and within-offer learning. The constant was selected with knowledge of the weaker setting, after CL869. It applies to every ball once a credible observation exists. All four starts unmodified. Four missed releases and four silent waits per role. A scheduled repeat can follow a missed release. Use all offers. No uncertainty on these estimates has been established. Two-second counts on reused simulations.

Of 84 additional records, 19 have identical retrieval and independent starting conditions to a saved history. Reuse those traces by reference. Replay all 84 from the saved observations and state and check hashes for the previous two roles. Run `python -m scripts.continual.rebound_controls` then `python -m scripts.continual.rebound_controls_score` after CL869. Generation and final verification used 175.00 and 25.24 Python CPU seconds excluding Node.
