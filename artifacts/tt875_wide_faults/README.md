# Can the coach recover the wide misses?

[Protocol](protocol.json) · [Summary](summary.json) · [Implementation](../../scripts/experimental/tt875_wide_faults.py)

Reissue every TT873 terminal approach from the historical start. At the camera cue let the frozen TT476 planning teacher take over, using public observations. Match incoming deliveries and independently reissue all teacher commands. These training interventions have advance knowledge that a mistake is coming. They give no streak or policy credit.

The teacher recovered **9 of 12** faults in 98.6 CPU seconds. By projected lateral coordinate at first sight, it recovered seven of eight left, one of three right and the sole central fault. On five occasions the learner had executed the previously acquired TT820 left skill and failed. The teacher recovered four of them. Continue with the new left movements. The right group misses the minimum of three recoveries.

Run `python -m scripts.experimental.tt875_wide_faults run`.
