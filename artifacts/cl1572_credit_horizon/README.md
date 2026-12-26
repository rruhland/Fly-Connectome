# CL1572 · Giving credit across drops

[Protocol and sources](PROTOCOL.md) · [Interventions](../../scripts/continual/credit_horizon.py) · [Scoring](../../scripts/continual/credit_horizon_score.py) · [Results](results.json) · [Tests](../../tests/test_credit_horizon.py)

**One earlier miss reversed the effect of a later correction.** On the same simulated release 157020, the acquired movement added two powered hits after the ordinary history and cost one after altering just the preceding movement. The previous release scored zero either way. The four-hit result on 157023 also survived the single change. Neither the prior timing rule nor its online version identified the useful cases reliably.

## One change at a time

Start with the [CL1570](../cl1570_settle_credit/README.md) base history. At each of 19 readable rises, enable the correction on just that drop. Keep learning throughout, and return to the original player on the next drop where one exists. Each branch shares all observations, learning and commands through the decision. Five offers with no cue remain unchanged by definition. Reconstruct how the prior and online timing rules would have selected from these same base histories. This differs from their actual histories in CL1570. Each total below sums differences across overlapping interventions. These are diagnostic effects, never streaks or scores for a single player.

| Selection | Changed now | Better / worse drops | Net now | Measured rapid turns before → after | Next available | Changed next action sequence | Net next |
|---|---:|---:|---:|---:|---:|---:|---:|
| Whenever readable | 19 | 3 / 4 | +2 | 12 → 22 | 17 | 9 | −1 |
| Practice timing | 9 | 1 / 3 | −1 | 3 → 3 | 9 | 5 | 0 |
| Updated timing | 11 | 1 / 4 | −2 | 7 → 10 | 11 | 6 | 0 |

The three gains were two hits each on 157020, 157023 and 157024. All three were on .84. The four losses were one each on 157005, 157010, 157021 and 157030, including a lost pair on 157005. Only 157020 cost an additional hit on the next release. Its effect over two drops is +1. The altered movement on 157023 changed the subsequent commands on 157024 but left one hit. Applying the new response on 157024 alone also produced the three hits seen under persistent use.

## The effect of earlier experience

Combine both studies on the second offer of installation 2. Each cell shows powered hits on 157020.

| Movement on 157019 | Ordinary on 157020 | Correction on 157020 |
|---|---:|---:|
| Ordinary | 3 | 5 |
| Correction | 3 | 2 |

The preceding miss yielded no duration label. It still changed the learned joint response and the observed optical drift. The two corrected 157020 histories first differed in shoulder target at read 5, two encoder counts apart, **before** contact and the first eligible rise adjustment at read 9. Both reached strong second and third impacts. The five-hit history barely retained the ball for the fourth at a radial distance of 72.93 mm, then reversed its lateral motion. The other lost it at the edge. This difference held from 35 through 55 mm scoring thresholds. See [CL1575](../cl1575_arm_swap/README.md) for a direct test of the response memory.

Verification rebuilt 2,018 active decisions and 11,474 mechanical records including repeated prefixes. In the CL1570 environment, regenerate with outputs absent using `python -m scripts.continual.credit_horizon G` for G from 0 through 3 and `python -m scripts.continual.credit_horizon_score`. Recorded CPU seconds 375.25 and 40.80. No hardware or qualification claim.
