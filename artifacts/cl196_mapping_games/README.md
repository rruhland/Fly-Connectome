# CL196 · Six launches of practice helped on complete games with new camera poses

[Protocol](PROTOCOL.md) · [Catalog and calibration](../../scripts/continual/mapping_games.py) · [Policy and scoring](../../scripts/continual/mapping_games_score.py) · [Results](results.json)

Carry the seven probabilities learned by [CL194](../cl194_visual_mapping/README.md) after the first stroke or the first six launches (11 shots). No camera alignment or correction is fit to either evaluation roster. Use CL181's gripper edges to align a wrist image at launch and a line fit to passive mask pairs to convert the blade-axis angle into the earlier image coordinate. Use the expected gain to select one of five wrist corrections. The arm uses stereo for play. Two of 96 wrist views had no reliable gripper edges. Both used the raw angle as in CL181. With continued learning, only the selected opening can change the belief using the CL166 optical estimate. A correction is fixed throughout a game.

Each cell shows mean successful openings / total legal returns across **16 complete starts**. A and B are different passive camera substitutions on the same starts. There are two disjoint rosters of 16, each with five recorded complete games per start. The 256 practice histories reuse these games. The original score checks and reissuance of 9,398 joint commands passed. Zero and geometry reproduce CL182 and CL183. No new games or qualification sample.

| Correction | CL174 A | CL174 B | CL183 A | CL183 B |
|---|---:|---:|---:|---:|
| No correction | 8 / 10 | 8 / 10 | 10 / 22 | 10 / 22 |
| One prior stroke | 8.16 / 11.50 | 8.11 / 11.54 | 10.44 / 20.89 | 9.86 / 18.10 |
| Six launches frozen | 11.82 / 20.62 | 10.84 / 21.20 | 12.82 / 26.02 | 11.60 / 22.70 |
| Only wins in practice | 11.43 / 19.71 | 10.54 / 19.95 | 12.50 / 24.55 | 11.47 / 21.92 |
| Only faults in practice | 8.55 / 12.19 | 8.40 / 11.97 | 10.65 / 21.05 | 10.23 / 19.13 |
| Six without aligning views | 8.06 / 13.54 | 8.86 / 13.53 | 10.72 / 21.77 | 11.14 / 22.91 |
| Reversed gain | 5.11 / 7.17 | 2.50 / 3.01 | 5.18 / 7.49 | 4.72 / 6.50 |
| Calibrated CL141 with alignment | 12 / 21 | 11 / 22 | 13 / 27 | 12 / 24 |
| Cold with continued updates | 12 / 20 | 10 / 18 | 13 / 29 | 11 / 23 |
| Six with continued updates | 11.98 / 20.95 | 10.97 / 19.89 | 12.99 / 27.03 | 10.99 / 20.99 |

**Transfer passed. Additional updates failed.** Frozen practice gained 3.85, 3.85, 4.80 and 4.77 openings vs no correction and displaced .03, 1.01, 1.98 and 3.17. The strongest earlier calibrated player still won more openings in every comparison. Continued updates reduced openings under the original nominal view on CL174 from 11.83 to 11, although CL183 rose from 11.71 to 12. The contact update assumes a fixed noise scale and can move an already useful prediction across a decision boundary.

The averaged per-history streak medians for six launches were .98, .98, 1.37 and 1.37. Mean immediate failures ranged from 3.18 to 5.16 per 16. Opponent misses averaged .91, .91, .02 and .01. A few longer games can change the total. None of this establishes 99% opponent reliability, performance of a wrist-only table player or hardware transfer.

Regenerate with `python -m scripts.continual.mapping_games` then `python -m scripts.continual.mapping_games_score`. Catalog checks, prior replay and feature extraction used 18.08 CPU seconds including imports within the driver.
