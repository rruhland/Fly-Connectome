# Control 17 · Retaining evidence separately from the inverse

[Protocol](PROTOCOL.md) · [Transfer rule](../../../scripts/continual/bounce_transfer.py)
· [Evaluator](../../../scripts/bouncing/transfer_score.py) · [Mixed development](mixed.json)
· [Nominal](nominal.json) · [Load](load.json) · [Switch](switch.json)

A full checkpoint contains the fit of a joint inverse and evidence about
its advantage over table training. They can disagree on the next drop.
The confidence condition retains the prior advantage and observation
count at each horizon but starts the regression at the CL694 table fit.
That makes a successful past horizon more responsive to **new** measured
movement, while the first command still comes from the table prior.
Fit alone retains the inverse matrices and resets the advantage counts.
All conditions update using their own acknowledged targets and feedback.

## Reproduction and new evidence

For development, Windows reproduced every recorded field common to the
fresh and carry runs from [Control 16](../control16/windows/mixed.json)
including exact rise sequences and update counts. Fresh scored 62,
carry 52, fit 47 and confidence 63. Simply erasing confidence made the
problem worse. This panel is excluded from the new totals.

| Transfer | Nominal | Load | Switch | Total | Early | 12–20 cm | Height MAE, mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh | 41 | 31 | 78 | 150 | 50 | 92 | 37.68 |
| Carry | 41 | 31 | 62 | 134 | 53 | 79 | 40.38 |
| Fit | 45 | 41 | 74 | 160 | 50 | 102 | 36.94 |
| Confidence | 41 | 45 | 82 | 168 | 49 | 108 | 37.02 |

The first rise sequences and rounded commands within each panel matched
for all four conditions. With confidence, six releases improved, five
tied and three regressed against fresh. Removing the best win leaves +10
against fresh and +23 against carry. The earliest changed target was
exchange 37, about 733 ms after release, compared with 21 for full carry.
Median per-drop mean weight on the updated even-horizon coefficients
was 0.039 fresh, 0.292 carry, 0.161 fit and 0.205 confidence. The
`early_weight` trace covers the first second from trial start, including
the 500 ms held prefix. The early score covers 1.5 s from release.

Switch changed from nominal to mixed to loaded after every two drops.
Carry lost nine rises on 15205. Confidence lost six on that same release
and regained seven on 15206. The early score dropped by one against
fresh. Confidence is the only component to pass this screen. Its gain
could still come from a generic increase in update weight. Replicate
against a displaced evidence control and both fixed and cold baselines
before changing the physical workflow.

Run `python -m scripts.bouncing.transfer_score mixed nominal load switch`
in the [Windows practice environment](../vision09/README.md). The command
prints pooled results for the panels you specify. Exclude mixed when
reproducing the new totals.
