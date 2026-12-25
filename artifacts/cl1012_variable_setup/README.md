# CL1012 · Does a measured outcome help beyond storing the view?

[Protocol](PROTOCOL.md) · [Sessions](../../scripts/continual/variable_setup.py) · [Verification](../../scripts/continual/variable_setup_score.py) · [Results](results.json)

**On fresh simulated histories, storing measured flight corrections preserved all 22 successful pairs of the visual control and gained four more.** The difference remained two after omitting the best session. Active hits increased in all four sessions. Six post-return blade motion flags vs four remain a concern.

Each session began with the same 3.67 s two-direction calibration. Each learner made three successful opening pairs across four sessions and 13 active hits. A pair means consecutive active contacts two and three after a passive opener. From then on, grip and wrist installation followed different dwell schedules while the external camera and room varied independently. The simulator carried the body through each handoff. Both learners kept learning within a drop. Both stored a wrist observation when the existing flight observer had a measurement. The control stored its prior prediction as the value. Each subsequently experienced its own sensor and motor consequences. First different postures at 101202, 101217, 101229 and 101241.

| Later offers | Count | Measured pairs | Control pairs | Through fourth | Active hits |
|---|---:|---:|---:|---:|---:|
| Repeat grip and wrist | 23 | 15 | 12 | 11 / 5 | 60 / 39 |
| New combination | 12 | 4 | 3 | 2 / 1 | 17 / 13 |
| First drop back at any earlier combination | 9 | 7 | 7 | 6 / 4 | 32 / 24 |
| Total | 44 | 26 | 22 | 19 / 10 | 109 / 76 |
| External view changed, overlapping | 17 | 13 | 10 | 8 / 3 | 50 / 32 |

The five returns to the initial grip and wrist combination all produced pairs for both. On wrist changes alone 4/10 vs 3/10, on grip changes 7/11 each. On the same observed wrist images, retaining measurements changed the quantized target on 35/44 offers. Mean absolute angular error after quantization was .72° vs 1.13°, but 1.36° vs 1.35° on wrist changes. Each learner obtained 40 lessons across 48 drops. Measured had 29 from pair successes and 11 from failures. Control had 25 and 15. [CL1013](../cl1013_repeat_lesson/README.md) isolates one label at a time.

Both missed the same eight starts. No held grants, writes during a held observation or pre-release writes in play. At 44.6 matched active seconds, measured turns/s 15.22 vs 15.34, rapid turns/s 1.75 vs 2.38 and median jerk/speed 660 vs 697. Peak blade travel in the first 100 ms after preparation 2.23 vs 3.37 mm. Two-second horizons and supervised exposure blocks. No inference about real release safety or unsupervised operation.

Run `python -m scripts.continual.native_batch variable_setup 0 1 2 3` then `python -m scripts.continual.variable_setup_score` with CL1006 dependencies. 476.68 Python CPU seconds excluding Node.
