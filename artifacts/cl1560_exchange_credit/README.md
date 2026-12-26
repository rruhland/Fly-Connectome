# CL1560 · What did the arm learn during the drops?

[Protocol](PROTOCOL.md) · [Active runs](../../scripts/continual/exchange_credit.py) · [Verification](../../scripts/continual/exchange_credit_score.py) · [Results](results.json) · [Tests](../../tests/test_exchange_credit.py)

**All three arms earned 24 powered hits. The three extra hits in [CL1557](../cl1557_flight_exchange/README.md) occurred even with the broad arm profile held fixed.** That result rules out attributing those three gains to arm learning. All players retained current camera feedback and other memories. The comparison cannot isolate the cause among those remaining factors.

## Isolate learning within one drop and across releases

Keep the [CL1555](../cl1555_flight_switch/README.md) combined law, launches, optics, braking and zero additional lateral correction. Four familiar simulated installations, six offers each, same order. The immediate estimator updates on each new encoder reading from earlier issued movements. Either keep the accumulated coefficients across attempts, reset them at every new drop, or freeze the original learned prior. Reuse the original carried trajectories and generate 48 new active attempts plus eight holds. The carried and reset players matched exactly on all first drops.

| Arm estimator | Scoring drops | Pairs | Hits by release order | Ordinary contacts | Hits at 35/40/45/50/55 mm |
|---|---:|---:|---|---:|---|
| Carried | 18 | 6 | 5 3 4 4 3 5 | 88 | 28/27/24/21/17 |
| Reset | 17 | 7 | 5 3 4 5 3 4 | 93 | 27/27/24/21/18 |
| Frozen | 17 | 7 | 5 3 4 5 3 4 | 98 | 27/27/24/19/14 |

All scored 9/4/5/6 by setup, median one, zero triples. Missed activation on the same two drops per arm, included. No held activations or post-expiry scores. Independent verification rebuilt 1,710 decisions and 12,192 simulated actuator receipts and checked every impulse and exposure record.

- All three earned a pair on each of 155502, 155505 and 155530. Their frozen third rises were 46.8, 49.8 and 50.1 mm.
- **Carry vs reset.** Changed commands on 18 attempts. On 155513 after the direction reversed, the carried player raised second-contact paddle speed from 117 to 151 mm/s. At contact three it fell from 219 to 143 mm/s. Rise fell from 48.4 to 43.0 mm, losing a pair. On 155515 it earned a first powered hit by lifting the second rebound from 42.8 to 49.2 mm. The starting references matched at both events. Each policy experienced its own prior movement.
- **Reset vs frozen.** Changed commands on all 22 activated drops. Every powered score tied at 45 mm. The four extra hits at a stricter 55 mm warrant measuring continuous rise, without changing the scoring criterion.

## Motion

| Arm estimator | Rapid turns, issued / measured | Measured speed °/s | Jerk/speed s⁻² | After expiry, median / peak ° |
|---|---:|---:|---:|---:|
| Carried | 75 / 23 | 16.27 | 567 | .140 / 1.95 |
| Reset | 61 / 19 | 16.83 | 554 | .197 / 2.35 |
| Frozen | 91 / 23 | 16.68 | 575 | .236 / 2.77 |

Use the 18.27 seconds of common active motion for these three players. CL1555 used different common intervals. The tail includes four more exchanges after stopping. Immediate updates without carry reduced both kinds of rapid reversal on this panel, but carrying the profile lost that advantage. This is one simulated clock and surface. No physical performance or general smoothness claim.

Run `python -m scripts.continual.exchange_credit G` for G from 0 to 3, then `python -m scripts.continual.exchange_credit_score`, in a disposable checkout with CL1555 present and CL1560 generated outputs absent.

Generation took 327.99 CPU seconds and standalone verification 28.16. A first complete run (347.20 and 27.02) exposed a potential recursive path lookup when opening the archived instant reference inside the generator's test context. Capturing the path before substituting it fixed this unused branch. The repeat reproduced all eight uncompressed active files byte for byte and every result, contrast and verification count. The ledger includes both runs with one standalone audit per run. Excludes tests and a redundant inline audit that inherited child CPU from generation.
