# CL608 · Which joints need a head start?

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/joint_lead.py) · [Verifier](../../scripts/continual/joint_lead_score.py) · [Evidence](results.json) · [Tests](../../tests/test_local_dynamics.py)

We supplied the elbow family from the previous legal credit and the full successful reference from first inward sight. We changed the earlier information given to the arm. Stable means legal at nominal ball height and with both ±1 mm shifts. The delivery stayed matched throughout with no clearance violations. All four rerun variants made contact in all 12 cases. Every positive control reproduced CL443.

| Additional information | Stable low / 6 | Stable prior / 6 |
|---|---:|---:|
| Neither sign (archived) | 0 | 5 |
| Wrist roll | 0 | 5 |
| Base pan | 5 | 5 |
| Both from eight ticks before inward sight | 4 | 6 |
| Both from credit | 6 | 6 |

On the six low challenges, three ticks before the expected impact the median absolute pan discrepancy from the positive control was .339 rad with roll alone and .027 with eight ticks of preview. With early pan alone the median roll discrepancy was .230 rad. Early pan warrants investigation. Even the delayed preview has hindsight timing and access to the eventual action.

Run `python -m scripts.continual.native_batch joint_lead 0 1 2 3`, then `python -m scripts.continual.joint_lead_score`. Primary implemented and verified this study. Reported CPU seconds were 229.17.
