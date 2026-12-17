# CL422 · Varying spin at the decision changed fifteen awards

[Plan](PROTOCOL.md) · [Native interventions](../../scripts/continual/spin_exchange.py) · [Audit](../../scripts/continual/spin_exchange_score.py) · [Evidence](results.json)

Apply [TT303's](../tt303_impact_spin/README.md) world-to-local spin replacement much earlier, at the initial movement cue before the incoming bounce. Test CL420's unchanged quantized rates from the same 136 native starts. In each worker block rotate observed spins among starts by half a block, erase spin or use the componentwise block median. Only the three local angular velocities can change in the captured state. Verify original outcomes exactly. No learner gets the intervention, true spin or any native measurement.

| Spin | Contact | Legal A / B | Stable | Gains / losses | Stable wins lost | Median difference in impact position |
|---|---:|---:|---:|---:|---:|---:|
| Actual | 121 | 55 / 41 | 82 | 0 / 0 | 0 | 0 mm |
| Another approach | 121 | 58 / 37 | 83 | 7 / 8 | 4 | 29.1 mm |
| Zero | 119 | 52 / 36 | 80 | 1 / 9 | 3 | 22.6 mm |
| Block median | 121 | 53 / 40 | 76 | 5 / 8 | 4 | 27.2 mm |

**Sensitivity passed.** A median spin change of 36.0 rad/s with donor replacement changed nine decisions on A and six on B. When both attempts contacted, median absolute contact-time difference was .125 ticks. Positions include motion of the arm and ball through any timing difference. The same instantaneous position and velocity can lead to different returns after the bounce. Neither the frequency under natural play nor the ability to predict this from past imagery follows from these interventions. The substituted spins need not match the recipient's previous history. No streak credit.

Under CL161 settings run `python -m scripts.continual.native_batch spin_exchange 0 1 2 3` and `python -m scripts.continual.spin_exchange_score`. 1,288 native branches used 87.90 worker CPU seconds in 39.72 seconds elapsed. [Public observation follow-up](../cl423_early_curve/README.md)
