# CL1142 · A simpler background did little when camera angle limited visibility

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/clear_desk.py) · [Verification](../../scripts/continual/clear_desk_score.py) · [Results](results.json)

Four new flexible tools, wrist offsets, scene and camera assignments, acquisition delays and ball substitutions. Use [CL1140](../cl1140_desk_visibility/README.md) scoring. Compare the table-derived response model on two walls, freezing that model after the first preparation and continuing from a generic response prior. Other training and visual adaptation continue throughout. Each session includes the ordinary automatic setup motion.

| Wall and body model | Starts / 32 | Active second | Pairs | Through fourth | Hits | Preparation flags / 36 |
|---|---:|---:|---:|---:|---:|---:|
| Textured, updating | 22 | 21 | 6 | 2 | 30 | 7 |
| Light, updating | 23 | 21 | 6 | 2 | 31 | 7 |
| Light, frozen after setup | 23 | 21 | 7 | 1 | 31 | 7 |
| Light, generic updating | 23 | 20 | 6 | 1 | 29 | 4 |

Each first set of four produced just one active lift. All players had median one and no eight. Best four on texture and five on light. One open trace per light player. Four held descents per player remained inactive. The simple wall helped only one start. Light updating lost 114217 compared with texture and retained all active seconds compared with both light controls. Matched rapid turns compared with frozen increased from 2.19 to 2.82/s and jerk per speed increased from 708 to 724. No consistent advantage from continued joint updates. Compared with generic it gained two hits and reduced jerk per speed from 780 to 722. This isolates one table-derived component.

On the light wall, six of nine missed starts lacked descent evidence. All six lacked a stationary reference at the tenth receipt. The other three had a broken wrist track, inconsistent onset time and failed clearance respectively. No false warnings on 23 starts. See [CL1143](../cl1143_held_view/README.md) to check the view from stills, [CL1144](../cl1144_fall_interval/README.md) for fall consistency, and [CL1145](../cl1145_learn_vertical/README.md) for learning from denied attempts.

Run `python -m scripts.continual.native_batch clear_desk 0 1 2 3` then `python -m scripts.continual.clear_desk_score`. Generation 637.41 and verification 154.03 Python CPU seconds. Generation also saves the initial side frames locally for CL1143.
