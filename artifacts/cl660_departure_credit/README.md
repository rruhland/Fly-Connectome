# CL660 · One weak return influenced 24 subsequent movements

[Protocol](PROTOCOL.md) · [Online controller](../../scripts/continual/departure_credit.py) · [Verification](../../scripts/continual/departure_credit_score.py) · [Evidence](results.json) · [Tests](../../tests/test_effect_modes.py)

Fit one direction from opposite CL658 movement experiments, taking the average difference in legal awards and normalizing its six components together. This gives (.442, −.737, −.295, .295, .295, 0). Keep the CL641 frozen arm, its direct feedback, assisted optical forecast, direction preference and automatic recovery. Each cue recalls a local weighted amount along the learned direction. After a win store the amount used. On a fault increase that amount by the observed deficit below 5.895 m/s, capped at one. The threshold comes from the lowest decile of CL642 legal forward plus upward velocities. Unreadable departures produce no stored example. Use the existing public outcome signal by the next approach. The terminal miss is resolved on the following start, leaving the last one pending.

| Memory | Eight complete CL624 development games | Total | Median | Immediate failures |
|---|---|---:|---:|---:|
| Across starts | 2 1 3 6 1 2 2 4 | 21 | 2 | 0 |
| Clear every start | 2 1 3 4 3 3 4 1 | 21 | 3 | 0 |
| Reverse direction | 2 1 3 1 1 8 1 1 | 18 | 1 | 0 |
| Always full | 3 1 1 1 0 1 2 2 | 11 | 1 | 1 |
| Original CL641 frozen | 2 1 3 4 3 3 4 1 | 21 | 3 | 0 |

Twenty-three readable observations included all 21 wins but just two of seven resolved faults. Only the second game's fault taught a nonzero increase. Its measured speed sum was 5.267. Its local credit and later stored successes gave nonzero amounts on 24 later approaches, many tiny, with peak .117. Carry gained two then lost two vs reset. Under this rule clearing each start discards the terminal failure before it can influence a new action. It therefore coincided with the unmodified arm. Stop this rule. A future mechanism needs direct evidence about the many faults with no visible departure.

The opponent answered all 21 legal returns for carry. Of 3,170 calls its policy p99 was 1.65 ms and maximum 4.87 ms. Full camera and policy loops exceeded 16.67 ms 280 times under parallel load. All 32 new games verified by exact public reissue and independent native replay. The reissue checker compares lesson logs after all starts to include delayed terminal credits. This replay-only change was made while collection ran, before the first record was saved. Run `python -m scripts.continual.native_batch departure_credit 0 1 2 3`, repeat with 4–7, then `python -m scripts.continual.departure_credit_score`. Primary design and verification with the departure signal suggested by task_credit. Recorded CPU 343.51 seconds.
