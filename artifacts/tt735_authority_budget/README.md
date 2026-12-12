# Existing movement choices leave too many misses unresolved

**Stop expanding selectors over these pulses.** On the 693 TT712 histories, 80 reached the slow or off-center conditions from TT734. They included 36 of 48 native failures. The unchanged simulation matched 71/80 physical labels. Require a real and modeled failure and at least one modeled legal action for a possible repair. This conservative comparison finds 22, under half the full 48. The required fraction was 70%.

| Subset | Receipts | Native faults | Also failed unchanged rehearsal | Late repair | Early repair | Both phases | Any timing |
|---|---:|---:|---:|---:|---:|---:|---:|
| TT708 | 34 | 16 | 14 | 8 | 9 | 10 | 10 |
| TT710 | 46 | 20 | 17 | 6 | 11 | 11 | 12 |
| Combined | 80 | 36 | 31 | 14 | 20 | 21 | 22 |

Grade unchanged and 16 opposite movement patterns in each of three timing conditions for every receipt, including successes. The approach uses TT670 on recorded TT553 commands. The TT655 drive uses simulated encoders and the original optical estimate at +10. Earlier starts must anticipate the need for intervention. Hindsight grants perfect access to every modeled alternative. It adds only eight repairs over the late phase alone, short of ten required for partial practice. Of 40 native and modeled unchanged successes, 39 had at least one losing alternative.

These 3,920 rehearsals took 70.4 worker CPU seconds after setup. The test neither bounds other action families nor proves how many actual failures can be fixed. Five real faults had an incorrect simulated success already. A live policy also changes its own feedback and later arrivals.

[Protocol](protocol.json) · [Paired practice arrays](summary.json) · [Implementation](../../scripts/experimental/tt735_authority_budget.py)

```bash
python -m scripts.experimental.tt735_authority_budget run
```
