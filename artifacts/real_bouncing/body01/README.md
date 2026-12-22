# Body 01 · Table memory helps early forecasts but misses command effects

[Prespecified comparison](PROTOCOL.md) · [All eight drops and hashes](results.json) · [Model](../../../scripts/continual/bounce_body.py)

Fit 1,149 delayed encoder exchanges from the first eight CL651 carry games.
A shared regression initializes independent per-axis online estimates of the next
30 Hz position change. All observations come from the public history and actual
reference changes. A forecast for an unissued candidate cannot create an update.
Each row is the mean absolute joint error in mrad, averaging drops equally.

| Model | First issued | First five | All issued | Issued axes only |
|---|---:|---:|---:|---:|
| Table then online | 0.629 | 0.922 | 0.497 | 0.719 |
| Frozen table | 0.461 | 1.050 | 0.827 | 1.127 |
| Online from scratch | 0.664 | 1.132 | 0.435 | 0.636 |
| Misassigned new actions | 0.516 | 1.216 | 0.659 | 0.972 |
| Stationary | 0.499 | 2.201 | 2.268 | 3.332 |
| Constant velocity | 0.805 | 1.588 | 1.485 | 2.068 |

The first-five test passed against frozen (12.2%, five wins, three losses) and
cold (18.5%, eight wins). Removing the largest gain left 0.086 and 0.175 mrad
respectively. Frozen won at first issue and cold won over the full drop.

At first command divergence from the CL692/694 joint-frozen runs, four of eight
observed effects were below encoder resolution. Predicting the action difference
gave **0.183 mrad** MAE versus **0.153** for zero. Do not select actions on
this result. CL609 and CL610 also found forecast gains could fail to improve
control. Test multiple steps and matched interventions with larger separation.
These are archived simulated observations with repeated setups. No new contacts
or hardware learning were scored.

Run `python -m scripts.continual.bounce_body_score` from the project root.
