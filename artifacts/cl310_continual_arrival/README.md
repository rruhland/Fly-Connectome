# CL310 · Carrying earlier optical errors helped most with a stronger speed adjustment

[Protocol](PROTOCOL.md) · [Policy](../../scripts/continual/continual_arrival.py) · [Native comparison](../../scripts/continual/continual_arrival_trials.py) · [Audit](../../scripts/continual/continual_arrival_score.py) · [Results](results.json)

Forty distinct development arrivals across three groups, each with two separately requested halves and two tables. Each group, direction and table starts with empty optical correction memory. The CL308 fixed lag servo receives one contact request based on earlier practice and previous optical errors, with implicit reference feedback. The fixed version can be unrolled at the cue. The experiment tests updates between different arrivals. No measurement from the current attempt affects its commands. Measurements from archived inbound camera histories all preceded native contact by at least half a control tick to rounding. The camera histories could differ under the new movements.

| Update | Regular targets / legal | Muted targets / legal | Muted targets by group |
|---|---:|---:|---|
| Continuous physical speed correction | 48 / 55 | 14 / 14 | 7, 2, 5 |
| Forecast only | 48 / 55 | 15 / 15 | 6, 4, 5 |
| Reset or frozen | 50 / 58 | 3 / 4 | 0, 2, 1 |
| Most recent | 50 / 57 | 15 / 15 | 7, 4, 4 |
| First only | 50 / 56 | 16 / 17 | 6, 2, 8 |
| Average camera error | 49 / 55 | 11 / 12 | 4, 3, 4 |
| Reverse | 50 / 57 | 0 / 0 | 0, 0, 0 |
| Legal only | 46 / 53 | 3 / 4 | 0, 2, 1 |
| Faults only | 50 / 55 | 15 / 15 | 8, 2, 5 |
| Earlier empirical drive scaled by observed pace loss | 49 / 56 | 33 / 38 | 18, 7, 8 |
| Fixed halfway | 52 / 54 | 8 / 9 | 4, 3, 1 |

The primary failed. It saved 11 muted targets and displaced none but tied reset on group B. It displaced four regular targets while saving two. Using just the first observed error did better. Only three of fourteen muted legal returns remained legal under both ±1 mm perturbations. Filtered updates use the policy's own binary result. The label itself is optical. The fault-only result indicates useful information in failures. No evidence for complementarity here.

The strongest comparison adjusted requested joint velocity in the CL261 drive direction proportional to the learned reduction in incoming pace. The scale and direction are engineered. Its muted target counts were 0/6 at first exposure, 4/6 after one observation, 7/18 over exposures 3–5 and 22/50 later. Seventeen of 38 legal survived both perturbations. It gained 21 targets while losing two against the primary. The change could reflect a need for a stronger drive even with no learning. Test against matched fixed alternatives and live acquisition before promoting it.

Worker CPU 107.93 seconds across 2,823 branches. Maximum primary write 1.59 ms. In a scratch CL161 environment run slots 0–3 of `python -m scripts.continual.continual_arrival_trials SLOT`. Audit records with `python -m scripts.continual.continual_arrival_score`.
