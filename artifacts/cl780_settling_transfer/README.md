# CL780 · Even the direction of added settling changes which starts survive

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/settling_cross.cjs) · [Scorer](../../scripts/continual/settling_cross.py) · [Results](results.json)

**Removing the extra recorded disturbance closed a four-start gap through fourth.** The [CL779](../cl779_free_motion/README.md) inverse used throughout recovered just one net success. The original controller lost three. In the quiet replay they tied with two gains and two losses each. Keep post-command movement as a priority for learning. A test with a single assumed disturbance sign can favor either controller.

| Source commands, active 2+3 / active 2–4 | Source | No extra | Single + | Single − | Repeat + | Repeat − |
|---|---:|---:|---:|---:|---:|---:|
| Gradual | 11 / 7 | 10 / 4 | 12 / 4 | 8 / 3 | 12 / 4 | 8 / 3 |
| Assisted extra speed | 15 / 11 | 13 / 9 | 15 / 5 | 11 / 10 | 15 / 8 | 11 / 9 |
| Inverse on opening | 11 / 7 | 10 / 5 | 11 / 4 | 9 / 4 | 11 / 5 | 9 / 4 |
| Inverse throughout | 11 / 3 | 11 / 4 | 12 / 5 | 10 / 5 | 11 / 5 | 10 / 2 |

Each column contains the same 16 starts per row. Source is the subset reproducing each release's actual sign and repetition. Additional repeat events vs a single disturbance changed zero through-fourth outcomes for gradual at + and two at −. This misses the registered four-change threshold. Repeat − vs no extra gained three and lost four, including the first event. For the full inverse, repeat − vs single − lost three without gains. For the [assisted teacher](../cl778_assisted_opening/README.md) repeat + vs single + gained three. Both repeated signs left the teacher ahead of gradual on both blades combined.

| Median joint path after command expiry, degrees | Eligible | Source | No extra | Repeat + | Repeat − |
|---|---:|---:|---:|---:|---:|
| Gradual | 14 | 1.58 | 1.53 | 1.45 | 1.75 |
| Assisted extra speed | 10 | 1.77 | 1.57 | 1.65 | 1.80 |
| Opening only | 15 | 1.53 | 1.10 | 1.57 | 1.65 |
| Throughout | 16 | 1.00 | .63 | .94 | 1.02 |

Reissue every original five-axis command from [CL775](../cl775_launch_energy/README.md), CL778 and CL779 until index 59 under original .70 conditions. Keep the original stop time. All 64 original paths reproduce every measured joint read and collision. The 320 replays include no added disturbance, a single wave of either polarity, and both signs of the [CL753](../cl753_repeat_settling/README.md) repeated response. The simulator retains its fitted joint lag and tool response in every case. The extra displacement norm peaks at .317° at the read clock. For the repeated condition, this also occurs after unchanged pitch commands. The single disturbance had ended by those holds. These amplitudes come from replay of one public detrended shoulder, elbow and wrist trace. Applying it repeatedly can overstate motion on quiet holds.

This is open-loop replay. An actor receiving different observations would issue different commands, and earlier decisions in the recorded sequences may already compensate for the original disturbance. No conclusions about a mechanical cause or changing a physical servo setting follow. [CL782](../cl782_motion_residue/README.md) tests forward prediction.

Use the CL775 environment. Final generation took 39.11 Python worker CPU seconds excluding Node. An earlier replay took 47.10 before aligning the hold flag to the previous issued command. Strike scores were unchanged.

```sh
python -m scripts.continual.settling_cross
python -m pytest -q tests/test_settling_cross.py
```
