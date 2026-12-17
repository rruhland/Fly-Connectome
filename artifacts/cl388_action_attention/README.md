# CL388 · Reward-only attention lost to simple fixed actions

[Protocol](PROTOCOL.md) · [Memory](../../scripts/continual/action_attention.py) · [Replay](../../scripts/continual/action_attention_score.py) · [Evidence](results.json.gz)

Two public keys. For tool changes use the wrist camera's log blade area. For motor changes use relative prediction errors from four simple response hypotheses on a common command prefix. Each experience contributes a weighted vote to the action actually taken. Gaussian weights, a symmetric two-count prior, no weight training and no task or condition label. The two studies start separately from empty memory. No cross-task training. A diagnostic of associative retrieval on discrete choices, not a trained transformer or a new continuous controller.

Six orders of three conditions, switching every two launches. Entries show average legal returns over a complete order and on revisits after the first six launches, using the same history of input shots. Orders reuse their shots. CL247 and CL236 use different launch sets. Revisit counts cover different numbers of offers by group. Each launch's feedback is withheld until all its decisions are made.

| Role | Tool A total / revisit | Tool B | Motor A | Motor B |
|---|---:|---:|---:|---:|
| Soft attention | 19.83 / 12.50 | 11.50 / 4.67 | 8.83 / 5.17 | 10.67 / 7.00 |
| Hard neighborhood | 22 / 13.33 | 10.67 / 4.67 | 8.33 / 4.83 | 10.50 / 6.67 |
| Reset at switch | 19 / 10.33 | 10.33 / 4.33 | 7.67 / 4.67 | 9.33 / 5.67 |
| Unchanged | 21.67 / 12 | 12.33 / 4.67 | 7.67 / 5 | 9 / 5.33 |
| Best fixed by total | 21.67 / 12 | 12.33 / 4.67 | 9.67 / 6 | 10.67 / 7 |
| Prior specialist | 24.33 / 15.33 | 12.50 / 4.67 | 10.33 / 6.33 | 11.33 / 7.33 |
| Hindsight ceiling | 27 / 16 | 16.33 / 5.67 | 11.67 / 7.33 | 13.67 / 9 |

Soft attention beat resetting at revisit in each group, but failed both studies. The specialist controls have extra structure, CL248 also uses landing side and nominal practice and CL236 has a practiced body observer. Wins alone never leave the initial greedy choice. Reversed feedback was competitive on the drive test. The learner observed few independent experiences per setting. Replacing kernels is a low priority. Seek denser action consequences, then test what attending to them contributes. Stability, paired displacements, individual decisions, early curves and orders are in the evidence file.

Sol 6.2 high reviewer benchmark_paths audited the historical interventions. The primary designed and implemented this comparison. Run `python -m scripts.continual.action_attention_score` under CL161 settings. 3.44 CPU seconds. The memory call per launch including all its decisions and writes took .46 ms p99, excluding feature extraction, policy execution and rendering.
