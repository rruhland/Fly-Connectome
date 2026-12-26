# CL1414 · A fixed grip exposes negative transfer

[Protocol](PROTOCOL.md) · [Players](../../scripts/continual/fixed_handle.py) · [Audit](../../scripts/continual/fixed_handle_score.py) · [Results](results.json)

**The CL1412 gain did not transfer.** With a fixed grip, learning flight corrections reduced drift but also reduced powered hits. Wrist appearance cannot distinguish these release changes. Keep visual preparation as a control. All four players still update their estimate of joint response.

Four new simulated setups, eight drops and a wait per setup. The first two keep release direction and the second two reverse spin and drift on drops 4–6 then restore both. New combinations of timing, arm response, cameras, grip, heights and release with one .565 and one .675 rebound per pair. The camera framing procedure applies simulated external adjustments of 7.93°, 0°, 8.44° and 1.07°. Active startup includes 110 calibration commands. This is an assisted setup.

| Preparation with same body learner | Hits | Powered second / also third | Persistent releases 1–3 / 4–6 / 7–8 | Reversing releases, same groups | First exit drift, mm/s |
|---|---:|---:|---|---|---:|
| Visual alignment only | 32 | 28 / 4 | 7 / 7 / 4 | 5 / 5 / 4 | 187 |
| Mean residual | 23 | 22 / 1 | 5 / 6 / 3 | 3 / 3 / 3 | 146 |
| Equal weights | 30 | 25 / 5 | 7 / 7 / 4 | 5 / 4 / 3 | 151 |
| CL1412 posterior | 29 | 26 / 3 | 7 / 6 / 3 | 5 / 4 / 4 | 145 |

The first impact is excluded. Each consecutive hit needs >50 mm/s upward tool speed and ≥45 mm rise. Median one in every condition. All first traces matched, three first drops scored, missed activation 141429, all four waits held. No triples or runs reaching eight. In order above, 6 / 5 / 5 / 5 of eight public Desk 65 activations had simulated neighbors on the four CL1342 optical measures. This is observational coverage only.

- Posterior gained 141416 vs visual but lost 141407, 141413, 141417 and 141422. It trailed visual at every 5 mm threshold from 35 through 55 mm. It gained 141426 vs equal but lost 141413 and 141417. Four rooms cannot distinguish small differences reliably.
- Over 23.23 matched seconds posterior vs visual had measured rapid reversals 2.066 vs 1.679/s, median speed 17.25 vs 17.16°/s and jerk per speed 570 vs 569. Issued rapid turns 3.659 vs 3.702/s. Median measured travel over 133 ms after the last active command .376° vs .575°. No overall smoothness improvement.

Run `python -m scripts.continual.native_batch fixed_handle 0 1 2 3` and repeat with successive groups of four through slot 15. Run `python -m scripts.continual.fixed_handle_score posterior`, repeat for vision, equal and mean, then run without an argument. Generation 877.85 CPU s and audit 333.08 s excluding external processes.
