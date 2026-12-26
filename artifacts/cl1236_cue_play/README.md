# CL1236 · Three powered fourth hits from a compact forecast

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/cue_play.cjs) · [Simulation](../../scripts/continual/cue_play.py) · [Replay](../../scripts/continual/cue_play_score.py) · [Results](results.json) · [Tests](../../tests/test_cue_play.py)

**The smaller timing model reached powered fourth contacts in three rooms.** Every one involved continued joint movement. It lost one earlier pair and still has a median run of one. The full timing model improved in prediction with continual learning but lost a hit in play compared with its retained weights.

Use the [CL1235](../cl1235_cue_lessons/README.md) prediction of a later camera revision on the first provisional forecast of the fourth and subsequent approaches. Keep it while that provisional estimate lasts. The pitch readout uses the corrected interval, the other channels retain the earlier clock. A current confirmed approach always replaces a provisional one. All roles continue learning their joint response. The continual variant updates the larger timing fit on visible transitions within and between drops. Each new installation starts from the same prior. Independent replay refits each update from accumulated normal equations, reconstructs the direct readout and checks receipts.

| Player on 32 drops | Powered seconds | Through third | Fourth touches after pair | Through fourth | All powered | Edge endings |
|---|---:|---:|---:|---:|---:|---:|
| [CL1232 fresh](../cl1232_response_blend/README.md) | 29 | 14 | 13 | 0 | 43 | 13 |
| Motion history, retained | 29 | 14 | 13 | 2 | 45 | 13 |
| Motion history, continual | 29 | 13 | 12 | 2 | 44 | 12 |
| Compact, retained | 29 | 13 | 12 | 3 | 45 | 14 |

The compact model gained powered fourths on 122705, 122716 and 122722, with face speeds 56, 57 and 61 mm/s. Pitch references traveled an average 44, 40 and 39 counts per joint between impacts. [CL1231](../cl1231_after_motion/README.md) showed that a residual swing could also produce hits without new pitch travel. These new results do not isolate how much of each hit came from blade flex. The compact model lost pair 122735. Net powered changes +1, +1, +1 and −1. Matched rapid turns per second 3.28 vs 3.23, normalized jerk 706 vs 707 per second squared. Both larger models increased rapid turns more than ten percent. All players had one missed activation and a preparation warning on 122722. No promotion.

The continual fit used 46 revisions. It lost a pair on 122714 and a triple on 122705 relative to retained, gaining a triple on 122716. [CL1237](../cl1237_revision_audit/README.md) separates timing changes at matched observations from differences in actions. [CL1238](../cl1238_compact_transfer/README.md) tests the compact model on new rooms.

Run `python -m scripts.continual.native_batch cue_play 0 1 2 3` then `python -m scripts.continual.cue_play_score`. Python CPU 656.54 s generation and 154.47 s verification, excluding Node.
