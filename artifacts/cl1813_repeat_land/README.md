# CL1813 · A stronger first motion survives unfamiliar arms

The learned [landing change](../cl1774_landing_play/README.md) cleared the development screen. In 48 fresh simulated drops it earned **77 vs 69 powered lifts**, making at least one on 46 vs 43. Both medians stayed at one. All eight first attempts produced at least one with the change. Both players update their response estimate on every movement from the same table-trained starting knowledge. They forget each drop. The difference measures a practiced bounce movement. For learning across attempts see [CL1814](../cl1814_rate_message/README.md).

| Same 48 offers | Powers ≥45 mm | At 50 mm | Rises regardless of speed | Timing floors 45 / 50 | Reached 1 / 2 / 3 / 4 / 8 |
|---|---:|---:|---:|---:|---|
| Earlier player | 69 | 67 | 77 | 64 / 58 | 43 / 22 / 4 / 0 / 0 |
| Landing feedback | 77 | 74 | 78 | 71 / 68 | 46 / 23 / 8 / 0 / 0 |

The first collision is excluded. Each following lift needs upward paddle speed over 50 mm/s and enough rise, in order and before observed stop. Timing floors sum each drop's minimum at 13 offsets across ±10 ms on the same commands. They measure sensitivity to mechanical timing. The two actual players each had independent changing images, gates, encoder feedback and decisions. The simulations inherit [CL1774's camera path](../cl1774_landing_play/README.md). The newer wrist and Desk imaging challenges are separate. Four unlaunched tests stayed inactive. Complete 60-step preparations, issued five-joint tapes, measured pitch trajectories, original contacts and off-time counts are checked under each setup.

| Stage | Drops | Earlier → learned powers | Measured rapid turns |
|---|---:|---:|---:|
| First on A | 8 | 12 → 14 | 14 → 11 |
| Repeat A or B | 24 | 35 → 38 | 30 → 21 |
| First on B | 8 | 13 → 13 | 11 → 12 |
| Restore A | 8 | 9 → 12 | 5 → 3 |

Nine powers gained against one lost. Seed 181307 fell from two to one. All earlier openings survived. The eight history differences were 0, +1, 0, +4, 0, 0, 0, +3. Four remain after excluding the best. The three gains occurred in histories with a faster initial response on most pitch joints. Pose and other properties also vary with the schedule. Use paired interventions before attributing a gain to any one of them.

**Smoothness.** Measured rapid pitch turns fell 60 → 47 over 50.83 → 50.73 s, issued 72 → 55. Measured normalized jerk 482.9 → 475.1, issued 541.0 → 528.8. Peak commanded tail measure zero. Livelier material accounts for the gain in measured turns, 26 → 10. Weaker material worsened 34 → 37. These measurements cannot certify a settled arm.

**Where the next lift fails.** [Descriptive check](breaks.json) using the [first uncredited contact](../../scripts/continual/repeat_land_breaks.py), after scoring. With weaker material, 19 of 24 failed on insufficient height alone, four on speed and height, one expired. The second active encounter after the initial collision had median speed 215 mm/s but only 31 mm of rise on the 23 still eligible with a contact. With livelier material 20 of 24 had no further contact in the record. That includes cases at the end of the horizon. Three others failed on both requirements and one on speed. Median radial offset grew from 26 to 64 mm from first to third eligible contact among changing survivors. Separate supplying enough lift on short flights from controlling outward travel on longer ones. Contact medians are reported as mm/s, mm and mm from center.

725.61 summed CPU seconds in the main receipts, including independent checks. No deployment, real equipment evidence or zero-practice bounce transfer.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/repeat_land.py) · [Tests](../../tests/test_repeat_land.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
.venv/bin/python -m scripts.continual.repeat_land 0 52 1
for i in {0..8}; do .venv/bin/python -m scripts.continual.repeat_land_score "$i"; done
.venv/bin/python -m scripts.continual.repeat_land_score results
.venv/bin/python -m scripts.continual.repeat_land_breaks
.venv/bin/python -m pytest -q tests/test_repeat_land.py
```
