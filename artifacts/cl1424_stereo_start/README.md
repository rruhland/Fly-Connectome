# CL1424 · Better angle estimates did not earn another bounce

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/stereo_start.py) · [Reconstruction](../../scripts/continual/stereo_start_score.py) · [Results](results.json)

On the four CL1420 setups the additional five stationary external frames improved average starting angle error from 1.65° to 1.42°. They were sampled alongside the wrist pictures, without extra action or simulated preparation time. The player continued learning the joint response with the original release guard.

**Every powered run at 45 mm matched wrist only on both camera schedules.** Opening scores 1 / 0 / 0 / 2. Seven pairs on each schedule. No triples. At ordinary cadence 24 hits, distributed 4 / 2 / 6 / 12. Zero and online scored 23. At 48 ms 23 hits, distributed 5 / 1 / 5 / 12. Missed the same three activations. All eight held controls stayed inactive. The same releases were reused across schedules.

- At 35 / 40 / 45 / 50 / 55 mm, 29 / 28 / 24 / 23 / 19 ordinary, 28 / 25 / 23 / 20 / 14 slower. Just one extra hit each at 50 and 40 mm respectively. Four-measure coverage of the Desk 65 images was six and five of eight vs six and four.
- Measured rapid turns per second 1.356 vs 1.314 wrist only and .995 vs 1.043 slower. Issued 3.686 vs 3.559 and 2.938 vs 2.891. Measured travel after the last command .820° vs .800° and .695° vs .695°. The more accurate estimate changed movement without a consistent advantage. Keep as an observation check. Work on physical authority and learned motor response before adding further calibration features.

Run `python -m scripts.continual.native_batch stereo_start 0 1 2 3` then slots 4–7. Run `python -m scripts.continual.stereo_start_score usual`, then slow and no arguments. Generation 353.58 CPU s, replay and scoring 94.79 s.
