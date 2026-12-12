# Use prior motion to get more distinct practice attempts

A simple sign fit on **11,435 earlier public motor transitions** increased median joint separation to 19.63 mrad, versus 0 around the ordinary command and 6.77 mrad around zero. It passed the physical response criterion. The new probes did not solve more shots than ordinary probes.

On 643 earlier strokes estimate the sign of the next acceleration by least squares from recent motion, reference lag and reference increment. Solve the fitted scalar equation once per motor for the increment giving zero predicted acceleration. At control eight on 31 mixed fast wing approaches, test opposite directions at a separation of 0.60 around this learned center. Clamp each center so both commands are available. Repeat for the ordinary command, zero and a separate full-rate control. Each pair changes one joint for one control. All subsequent commands stay fixed. The evaluator measures joint separation two controls later, before contact.

| Pair center | Under 0.1 mrad out of 155 | Median separation | Faults with any legal attempt out of 20 |
|---|---:|---:|---:|
| Ordinary | 81 | 0.00 mrad | 7 |
| Zero | 65 | 6.77 mrad | 4 |
| Learned | 46 | 19.63 mrad | 6 |
| Full ±0.8 rates | 44 | 28.01 mrad | 9 |

At equal span, the learned center reduced unresponsive pairs by 43% versus ordinary and 29% versus zero. Wrist bend still lacked response in 18/31. Across the 11 original wins, 94 of 110 learned-center attempts retained the award versus 105 of 110 ordinary. Treat the method as an experimental training tool. Selecting a successful attempt using its later result would leak information. No fresh games or online policy scores here.

[Training method and coefficients](protocol.json) · [Measurements](summary.json) · [Runner](../../scripts/experimental/tt1438_effort_probe.py)
