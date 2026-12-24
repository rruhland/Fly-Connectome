# CL981 · What does a returning wrist camera tell the arm?

[Protocol](PROTOCOL.md) · [Trials](../../scripts/continual/mount_play.py) · [Reconstruction](../../scripts/continual/mount_play_score.py) · [Results](results.json)

**Using the wrist view to retrieve earlier corrections gave 15 active pairs in 24 revisits vs six with fixed calibration. The first compatible lesson also gave 15.** When returning immediately after another setup the result was five of eight vs zero using the latest lesson. Rapid changes of joint direction increased even over equal durations.

| Calibration on 24 revisits | Through contact 3 / 4 | Total active | Median longest / best | Live at 8 s | Mean absolute tilt |
|---|---:|---:|---:|---:|---:|
| CL980 recall | 15 / 13 | 162 | 3 / 23 | 6 | .54° |
| First compatible | 15 / 12 | 168 | 2.5 / 23 | 6 | .43° |
| Raw distance | 10 / 9 | 151 | 1 / 23 | 6 | .86° |
| Pooled | 7 / 4 | 44 | 1 / 8 | 0 | 1.60° |
| Latest | 10 / 9 | 119 | 1 / 22 | 4 | 1.48° |
| Fixed CL974 | 6 / 4 | 67 | 1 / 21 | 2 | 1.28° |
| Zero | 3 / 0 | 22 | 1 / 2 | 0 | 1.79° |

The opening contact is passive. A pair needs active contacts two and three, a triple also needs four. Every release counts. Recall gained nine pairs and displaced none vs fixed, eight and none vs pooled. Net gains per history were 2, 1, 0, 6 vs fixed and 3, 1, 0, 4 vs pooled. Active gains were positive in all histories, still +75 vs fixed and +96 vs pooled excluding each largest single gain. With raw distance there were five extra pairs for recall but removing the largest gain left −9 hits. Against first compatible, one pair gained and one lost, −25 hits after trimming. Neither the distance correction nor the extra averaging earned separate credit.

Recall and fixed tied on the eight first encounters with each wrist, five pairs, three triples and 51 active hits, including three pairs on four cold starts. Across 32 releases recall had 20 pairs, 16 triples, 213 active hits vs fixed 11, 7, 118. First compatible had 20, 15, 219. The .83 response accounted for 185 of 213 recall hits and all eight runs still live at eight seconds. Median longest 12 for .83 vs 1.5 for .74. Five missed activations each. No new misses vs fixed, early play or play on held descents.

Using [CL975](../cl975_paired_turns/README.md) on paired play for 53.87 seconds each, measured reversals/s were 18.16 vs 17.64 fixed, median jerk/speed 650 vs 633. Both passed. Rapid reversals/s rose 2.08 to 2.75 (+32%). Across the full 87.03 vs 53.90 seconds they were 2.86 vs 2.08. Median stop excursion .124° vs .120°. Keep the movement risk open.

## Interpretation and reproduction

Four simulated histories with two wrist settings in order A A B B A A B B and a held descent each. Wrist and external cameras change independently, with a fresh external background each time. Grip, flexibility, disturbance and ball response vary. Do not compare absolute scores to CL972 as a controlled change. From five empty wrist frames, [CL980](../cl980_mount_recall/README.md) matches earlier optical feedback corrected for incoming ball motion and applied pitch. First compatible uses the earliest stored match with weight at least exp(−2). The reported confidence is the peak similarity, even for a fixed estimate. True tilt is diagnostic only.

Each role uses its own observations and feedback with shared simulation only at identical applied pitch on the same release. Reconstruction checks features, memory, references, commands and responses. All use the CL952 body prior, CL956 within-drop adaptation and assisted preparation. Fixed freezes only wrist calibration. No physical test or evidence for unassisted first-drop transfer.

With CL972 dependencies run `python -m scripts.continual.native_batch mount_play 0 1 2 3` and `python -m scripts.continual.mount_play_score`. Generation and reconstruction took 1,352.87 Python CPU seconds excluding Node.
