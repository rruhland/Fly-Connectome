# Learn the flight height at the net from camera feedback

In historical TT806 and TT811 games there were 21 net separations on legal arm returns that received a reply. **16 were followed immediately by an arm fault.** Nine occurred before 30 returns, seven followed by a fault. The pattern motivated this test. A net touch can change the physical opponent's reply and can also mark an already difficult shot. It does not itself end a streak.

At tick ten anticipate one direct movement using the learned body response. Estimate the crossing height under gravity with a first-order horizontal drag adjustment. After each award use the last available outgoing near-side camera reading within 28 cm of the net to train a recursive least squares correction. Mistakes receive four times the weight of successes. Unseen outcomes supply no height target. Native net contact labels and the subsequent award only grade the predictions. Carry height memory across rosters in order. Original movement and clock histories are preserved.

| Height below 1.06 m before return 30 | Alerts | Net contacts | Immediate or following faults on those contacts |
|---|---:|---:|---:|
| Physical | 30 | 8 | 8 |
| Reset by game | 65 | 8 | 8 |
| Wins only | 55 | 9 | 8 |
| Faults only | 272 | 14 | 12 |
| Locked after first roster | 75 | 11 | 10 |
| Carry | 75 | 11 | 10 |

On the final three rosters, including late attempts, carry caught 18 contacts in 100 alerts versus 13 in 45 for physical, 14 in 91 for reset and 17 in 96 for locked. Carry had a 65.2 mm mean absolute error, slightly worse than 64.8 mm with wins only. The observed advantage over physical came at lower precision. No evidence yet that the prediction buys longer streaks. [TT835](../tt835_net_response/README.md) tests the intervention. [TT836](../tt836_clearance_memory/README.md) checks sequential use.

[Protocol](protocol.json) · [Summary](summary.json) · [Code](../../scripts/experimental/tt834_net_margin.py). Run `python -m scripts.experimental.tt834_net_margin run`. About 16.6 CPU seconds.
