# Learning the motor drive throughout a stroke

[Design](protocol.json) · [Public learner](../../scripts/experimental/so101_phase.py) · [Game runner](../../scripts/experimental/tt976_phase_learning.py) · [Results](phase.json) · [Decision](summary.json)

At each visible inbound control, combine optical time and predicted crossing with body position, velocity and tracking error. Reconstruct the drive by adding encoder feedback back to the issued command. Locally regress the successful drives and increase the correction with nearby failed experience. Keep the existing command without adequate support. After each outcome, add the active observations, actual drives and award to memory. No hidden observations, search or gradients in the controller.

The starting library holds 52,866 observations of which 51,220 were from legal returns, from 96 earlier TT905, TT919, TT934 and TT957 games. Fitting took 4.7 CPU seconds. The player continued learning from the same TT957 endpoint used by TT969. These were the first twelve previously played TT969 starts.

| Policy | Median | Total | Immediate losses |
|---|---:|---:|---:|
| Earlier | 3.5 | 53 | 0 |
| Phase feedback | 5.5 | 70 | 1 |

The partner answered all 70. Live play and public reconstruction took 112 CPU seconds. Stop here. Every first command difference was on a shot the earlier player won. The planned two net first saves were therefore impossible, and a new immediate loss independently missed the gate. [TT977](../tt977_all_arrivals/README.md) compares both actions at every earlier opportunity. No second block or tuning.

Use the committed plan and bank with `python -m scripts.experimental.tt976_phase_learning run` and then `report`. See [tests](../../tests/test_tt976_phase_learning.py).
