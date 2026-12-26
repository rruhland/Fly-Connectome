# CL1575 · Exchange the arm's remembered response

[Protocol](PROTOCOL.md) · [Intervention and verification](../../scripts/continual/arm_swap.py) · [Motor wrapper](../../scripts/continual/arm_swap.cjs) · [Tests](../../tests/test_arm_swap.py)

**On 157033 swapping only the learned actuator response exchanged the entire command stream and the score in both directions. On 157020 it destroyed the five-hit run but failed to recreate it in the other history.** These two selected examples show why an update should be evaluated with the other parts of the system it affects. They provide no estimate of average benefit.

## What changed

Run each [CL1570](../cl1570_settle_credit/README.md) or [CL1572](../cl1572_credit_horizon/README.md) history through all earlier offers. For the final offer only, substitute the active pitch observer's 24 coefficients and covariance learned from the other public action and encoder history, before incorporating the first current encoder. Preserve the recipient's Ready sequence, optical, timing, and other memory. Keep updating from new commands and encoders. The ordinary session profile is still logged as local_body. It differs from the transplanted active observer. Reconstruct both profiles independently in Python, and verify cues, decisions, limits, exposure timing and actuator receipts.

| Offer and recipient | Prior borrowed from | First different read | Hits | Measured rapid turns | First command differing from donor |
|---|---|---:|---:|---:|---:|
| [157020, current correction alone](once.json) | Both drops corrected | 5 | 5 → 2 | 3 → 1 | None |
| [157020, both corrected](always.json) | Current alone | 5 | 2 → 2 | 1 → 3 | 15 |
| [157033, practiced timing](prior.json) | Updated timing | 14 | 1 → 2 | 2 → 1 | None |
| [157033, updated timing](online.json) | Practiced timing | 14 | 2 → 1 | 1 → 2 | None |

On 157020 the remembered shoulder response changed between .1592 and .0937. Moving the observer exchanged the shoulder command by two counts at read 5 each way. With the stronger remembered response inside the previously unsuccessful history, a one-count wrist difference from the donor reappeared at read 15. It still lost the ball after contact three. The actual side imagery and ball and arm motion differed slightly between histories, even with equal commands. This exchange leaves their individual effects unresolved.

On 157033 both timing decisions were off. The observer changed one shoulder count at read 14. Six ordinary contacts persisted. The third rise shifted between 44.3 and 47.2 mm. Of the five thresholds from 35 to 55 mm only the standard 45 mm threshold changed the count. The response estimate causally affected joint actions but this single extra hit has little margin.

Four simulations, 385 independently rebuilt active decisions and 2,324 mechanical records including repeated prefixes. In a disposable checkout with generated outputs absent, run `python -m scripts.continual.arm_swap SLOT` with SLOT from 0 through 3 using the CL1570 environment. CPU 76.86 seconds. This diagnostic requires alternate histories. No proposal to select one using simulation scores during deployment.
