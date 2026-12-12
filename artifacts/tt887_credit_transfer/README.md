# Paired transfer to four earlier blocks

[Design](protocol.json) · [Recorded decisions and outcomes](summary.json) · [Code](../../scripts/experimental/tt887_credit_transfer.py)

Practice on all 59 TT865 alerts before return 30. These are separate from the [TT886](../tt886_intervention_credit/README.md) fitting games. Prior outcomes and alert counts were known. On every approach compare and reissue the four movements under native physics. Score each strategy before updating from the matched awards. Each subsequent shot comes from the original game regardless of the training change.

| Action memory | Saved | Lost | First half net | All net |
|---|---:|---:|---:|---:|
| Frozen after TT886 | 6 | 1 | 4 | 5 |
| Start empty | 3 | 1 | 1 | 2 |
| Start empty each game | 0 | 0 | 0 | 0 |
| Add only gains | 6 | 1 | 4 | 5 |
| Subtract only losses | 6 | 1 | 4 | 5 |
| Carry all | 6 | 1 | 4 | 5 |

Of nine faults, six could be rescued with any of these actions. The transferred rule got all six and spoiled one win. Net by block was +4, 0, −1, +2. Earlier practice accelerated use relative to starting empty. The learned rule still coincides with a fixed choice by predicted error. Further matched training did not improve the score over freezing. Keep the TT886 rule fixed for [direct play](../tt889_transfer_games/protocol.json) with the existing timing and movement memory online. This is evidence about single responses. No streak credit.

Run `python -m scripts.experimental.tt887_credit_transfer 0` through worker 3, then `report`. About 499 CPU seconds.
