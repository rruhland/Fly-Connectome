# CL986 · Redistributing the same pitch correction

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/joint_balance.cjs) · [Trials](../../scripts/continual/joint_balance.py) · [Audit](../../scripts/continual/joint_balance_score.py) · [Results](results.json)

**Reject this redistribution.** It preserved 19 successful second drops and 16 runs through contact four but increased measured reversals. The median longest active run declined from four to three. The extra hit disappeared on removal of the best gain.

The three pitch joints have similar but unequal contributions to blade height. Adding three encoder steps to the shoulder and subtracting two at the elbow and one at the wrist preserves total requested pitch and changes the predicted height at Ready by only .013 mm. The reverse change does the same with opposite sign. Select the component along this direction that minimizes squared command increments plus their squared change, with at most one unit per tick. Stay within both relative and absolute limits. Feed the issued movement back to the estimators. This constraint applies to each decision. Different joint responses and later feedback can still change the actual posture.

Replay all [CL985](../cl985_roll_gap/README.md) retain preparations, two seconds, 24 simulated second attempts and four held descents. Check the common prefix, reconstruct the discrete decision by independent enumeration and check measured motion and outcome. All 22 activations changed, 298 of 1,092 active commands. Same two missed starts, no early or held play.

| Measurement | Redistributed | CL985 retain |
|---|---:|---:|
| Active hits / near 16 cm | 77 / 23 | 76 / 25 |
| .74 hits / .83 hits | 32 / 45 | 32 / 44 |
| Live at two seconds | 10 | 11 |
| Measured turns/s, matched | 16.27 | 15.79 |
| Measured rapid turns/s, matched | 3.12 | 3.24 |
| Requested rapid turns/s, matched | 8.84 | 8.33 |
| Median measured jerk/speed | 643 | 655 |
| Measured rapid turns/s, full | 3.13 | 3.22 |

The 35.53 matched seconds show lower travel per second but more changes in direction. On ten common stops, median excursion .018° vs .063°. Hits gained on two releases and lost on two. The weak ball reached the height band zero times for either controller. Same assisted preparation and passive opening, with no new hardware claim.

With CL985 dependencies run `python -m scripts.continual.native_batch joint_balance 0 1 2 3` then `python -m scripts.continual.joint_balance_score`. 148.60 Python CPU seconds excluding Node.
