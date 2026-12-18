# CL524 · Read the arm with the wrist camera

[Plan](PROTOCOL.md) · [Native controller and views](../../scripts/continual/wrist_exchange.py) · [Masked reissue](../../scripts/continual/wrist_exchange_score.py) · [Results](results.json) · [Tests](../../tests/test_wrist_exchange.py)

[CL517](../cl517_clock_transfer/README.md) sampled the arm at the exact instant the servo command was applied. That leaves no time to compute or transmit. Here take the encoder reading 16.67 ms before each write, synchronized with the wrist image. Use it to register that wrist ray directly, and as the latest body observation for the next command. Keep a separate initial alignment. The outside observation still supplies the timestamp for the paired position, delivered to the motor four ticks later. Apply expiry with an assumed optical completion at 60 ms. On expiry, stop updating and hold existing references in simulation. The masked replay replaced every post-initial even-tick joint reading with NaN. It reproduced all commands. The native evaluator also independently reissued and checked the events.

| Six-second drops | High lower | High upper | Shifted lower | Shifted upper | Sum |
|---|---:|---:|---:|---:|---:|
| Joint read at write, CL517 | 22 | 17 | 10 | 15 | 64 |
| Earlier read | 17 | 15 | 9 | 11 | 52 |
| Stationary | 3 | 3 | 3 | 3 | 12 |

Both high runs reached the time limit. The changed lower case expired on tick 342 of 344. The other three ran through termination. The first change against CL517 was at tick 12 for every release. The first ball-driven write was at tick 10, about 42–52 ms before initial contact. Every score dropped. This schedule retained 81% of the pooled total and passed the feasibility screen. It also changed wrist registration, so the effect of changing just the encoder age is unresolved. Keep it as a comparator for realistic timing trials. [CL526](../cl526_write_guard/README.md) examines command deadlines. All rendered ticks missed real time. No physical test.

Use CL505 settings and the private simulation profile. Run `python -m scripts.continual.native_batch wrist_exchange 0 1` then repeat with slots 2 and 3, then `python -m scripts.continual.wrist_exchange_score`. Primary, 149.20 worker CPU seconds and 101.65 plus 65.89 seconds elapsed under concurrent load.
