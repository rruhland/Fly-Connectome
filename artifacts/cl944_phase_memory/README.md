# CL944 · Remembering delay improved identification without improving returns

[Protocol](PROTOCOL.md) · [Native controls](../../scripts/continual/phase_memory_trials.py) · [Learner](../../scripts/continual/encoder_phase.py) · [Results](results.json) · [Tests](../../tests/test_encoder_phase.py)

Learn a nominal trajectory from CL943's 137 stock prefixes, including mistakes. A ridge fit predicts the first six five-axis encoder displacements from initial tracking error, issued commands and their signed squares. Compare the observed, encoder-rounded prefix with the predicted progression shifted by zero to three control cycles. Update probabilities from squared error and a .006 rad scale, mixing 20% uniform mass into the prior on each new stroke. Issue the most likely shift with CL943's cubic clock adjustment. No body label or future encoder is used to choose.

Use all 183 CL909 approaches in four conditions. In order these are stock, 75% strength delayed one cycle, stock delayed three, and 90% delayed two. Four rotations switch conditions every four launches. The same inputs and outcomes are reused in four separate constant-condition streams. Only the nominal reference stream was originally played. These are individual opportunities, not rally lengths.

| Decision | Constant streams legal / stable | Switching legal / stable | Exact delay, switching | Command variation, switching |
|---|---:|---:|---:|---:|
| No advance | 473 / 367 | 473 / 367 | 183 | 3.46 |
| Always two | 512 / 439 | 512 / 439 | 183 | 4.26 |
| CL942 practiced reward | 515 / 448 | 515 / 448 | 546 | 3.95 |
| Command displacement as template | 518 / 454 | 518 / 455 | 320 | 4.28 |
| Previous belief only | 516 / 453 | 513 / 451 | 678 | 4.05 |
| Current prefix only | 516 / 453 | 516 / 453 | 684 | 4.08 |
| Carry plus prefix | 516 / 453 | 515 / 453 | 698 | 4.06 |

Of 732 matched decisions, carrying the posterior raised exact identification from 684 to 714 with constant bodies and to 698 with switches. On switches it changed 50 decisions versus prefix only and lost one net return. It retained all stock wins, added 46 returns and displaced four elsewhere. Unadjusted command displacement predicted the actual delivery delay poorly yet won three more, displacing ten wins. The most useful adjustment can compensate tracking as well as delay.

Command variation rose 17% over unchanged, exceeding the limit. [CL945](../cl945_smooth_phase/README.md) spreads the phase correction across the available approach. [CL946](../cl946_phase_controls/README.md) compares all decisions using that smoother movement.

Run `python -m scripts.continual.native_batch phase_memory_trials 0 1 2 3` then `python -m scripts.continual.encoder_phase`. Recorded CPU 172.21 s.
