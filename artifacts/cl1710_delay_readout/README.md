# CL1710 · Recognizing the arm's speed protected first lifts at a cost

**Reject the timing correction.** It recovered three first lifts and displaced four second lifts. All four losses were on correctly classified faster bodies. The cue sign matched the assigned speed family on 93/96 trials.

[Protocol](PROTOCOL.md) · [Learner and replay](../../scripts/continual/delay_readout.py) · [Coefficients](fit.json) · [Histories](results.json.gz) · [Group audit](../../scripts/continual/delay_readout_groups.py) · [Omissions](groups.json) · [Drift and speed analysis](../cl1714_repeat_cause/README.md)

Condition the [CL1704](../cl1704_ready_from_table/README.md) empirical joint-response prior on the public targets and encoders of ordinary positioning. Divide the first moment of the fitted impulse by its total gain, adding weight .25 at 2.5 reads to stabilize the ratio. Subtract the corresponding practice estimate, average the three differences and clip at ±1. A stationary preparation gives zero. Multiply this scalar by twelve learned coefficients on four smooth time features to adjust direct joint rates. Keep the original active updates, previous pitch history and constraints. Reversed negates the cue. Startup uses the initial cue on every offer.

Practice on CL1680 and CL1684 with faster and slower assignments, 12 rounds of paired perturbations. Weight first lifts, higher rises, preservation of earned scores, rapid turns and stopping travel. Test on 24 different CL1693 films. Each camera group supplies its own four pairs of new simulated responses in alternating orders. Change after two offers and restore after four. The simulator reissues the archived positioning movement to supply new encoder evidence. Subsequent pitch commands update their own observers, with unchanged camera history, permission windows and other axes. These are repeated mechanical trials.

| Estimate | Powers | ≥50 mm | ±10 ms floor | Reached one / two / three | First offers, powers | Rapid turns measured / issued |
|---|---:|---:|---:|---:|---:|---:|
| Original | 101 | 100 | 94 | 78 / 22 / 1 | 20 | 43 / 46 |
| Signed | 100 | 98 | 92 | 81 / 18 / 1 | 18 | 31 / 42 |
| Reversed | 92 | 91 | 75 | 73 / 19 / 0 | 16 | 41 / 40 |
| Startup | 96 | 93 | 86 | 78 / 17 / 1 | 18 | 38 / 51 |

No fourth hits. Signed changed 95/96 movements. Gains came from 169313 twice and 169314 once. Costs came from 169321, 169328 twice and 169333. All gains came from the same camera group. The inherited summary's omission list removes a six-offer order. Omitting whole camera groups instead gives signed minus original −1, −4, 0, +2. On the 24 original responses signed earned 27 vs 28, losing a first lift on the sixth offer 169315. This is no evidence of improved live play.

CPU 29.38 s fitting and 2.95 s scoring, excluding the small grouping check. Use the [CL1709 environment](../cl1709_plant_switch/README.md#reproduce), a clean output directory with the protocol, and run

```sh
.venv/bin/python -m scripts.continual.delay_readout fit
.venv/bin/python -m scripts.continual.delay_readout test
.venv/bin/python -m scripts.continual.delay_readout_groups
```
