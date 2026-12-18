# CL454 · One update can still be too late

[Plan](PROTOCOL.md) · [Update](../../scripts/continual/one_contact.py) · [Trials](../../scripts/continual/one_contact_trials.py) · [Audit](../../scripts/continual/transfer_audit.py)

On the first new arc, change how the motor interprets wrist position, recompute sensitivities and preserve its working reference and learned inverse. The experiment uses CL442 without a requested height, position or optical tool survey. Compare to the separate CL445–446 survey before release. Counts stop on a gap. A star marks a run still active at three seconds. Drift measures horizontal distance between the first public ball reading and latest reading by the update.

| Tool and outside camera | Original | Update | Reverse | Preflight survey | First changed tick | Drift mm | Update peak °/s over 50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nominal | 6 | 8* | 9* | 8* | 21 | 1.8 | 11.4 |
| −3° | 2 | 4 | 2 | 9 | 21 | 24.1 | 43.5 |
| +3° | 2 | 4 | 2 | 8 | 21 | 23.6 | 57.6 |
| −2° high | 3 | 7 | 2 | 8* | 22 | 17.0 | 33.6 |
| −2° right | 4 | 10* | 2 | 9* | 20 | 11.1 | 26.9 |
| +4° high | 1 | 1 | 1 | 5 | 22 | 31.4 | 59.9 |
| +4° left | 1 | 1 | 1 | 9* | 22 | 32.2 | 49.0 |

Four of six tilted cases reached three. Their total rose from 13 to 27 vs reversed 10. Each advantage remained positive excluding the best pair. Neither +4° case recovered despite accurate inference. Static surveying remains preferable before a first drop where feasible. No measured physical safety claim. See [CL449](../cl449_async_views/README.md) for setup. Run `python -m scripts.continual.native_batch one_contact_trials 0 1 2 3` then slots 4–6. Primary, 122.92 CPU seconds.
