# CL868 · Position feedback kept two drifting balls up longer

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/flight_ends.py) · [Full replay](../../scripts/continual/flight_ends_score.py) · [Results](results.json) · [Tests](../../tests/test_flight_ends.py)

The two separate corrections tied at four seconds in [CL866](../cl866_flight_error/README.md). Following every open run for up to 30 seconds gave the advantage to steering toward the middle along the blade. **Position gained 108 active bounces, still 32 after removing its best gain. The median stayed at 2.5.** Both wins came on the flexible assembly. The position correction is a supplied feedback rule. It sets a stronger reference for learning.

| Eight development drops | Active | Near 16 cm | 86402 | 86406 | 86410 | Other five together |
|---|---:|---:|---:|---:|---:|---:|
| Original | 112 | 21 | 92+ | 6 | 7 | 7 |
| Position | 220 | 134 | 90+ | 40 | 83+ | 7 |
| Learned flight error | 121 | 62 | 88+ | 14 | 12 | 7 |

A plus means still in play at 30 s. Compare counts through the limit only. The unchanged five scored 2, 1, 0, 3 and 1. Each arm missed 86407, reached five active pairs and four runs through fourth. Learning gained nine over the baseline, just one excluding 86406. It fell 99 behind position. No evidence that the extra learning rule is worth keeping.

Verify all six extensions from the first observation, including camera delivery, action and physics replay. The original uses the [CL864](../cl864_body_diversity/README.md) and [CL865](../cl865_diverse_ends/README.md) broad runs with matching four-second prefixes. Retain CL866 movement and negative checks. Over the next 500 ms at the added shared expiry on 86406 both reached .080° excursion, with four turns for position and two for learning. The latter also expired on 86410 with .071° excursion and zero turns. No settling measurement for live trials.

All use the same assisted preparation, clock, pitch updates and wrist line. The results reuse the drops that suggested the corrections. Test fresh interactions before inferring generalization. Neither carried learning across releases. No table or physical qualification.

Use CL866 dependencies. Run `python -m scripts.continual.flight_ends` then `python -m scripts.continual.flight_ends_score`. Generation and scoring cost 201.08 and 14.90 Python CPU seconds excluding Node.
