# TT347 — a faster paddle is not necessarily a better strike

The frozen learned controller tracked joint velocity much better on eight separated achieved-body targets. Using that capability to reproduce a publicly learned contact pose and rate yielded **no new real answered return** on two eligible touched faults. The third fault had no usable public target. The earlier paid control still drew a legal powered answer under both learned actions. [Independent moving body test](endpoint-results.json) · [Physical ball results](physical-results.json)

## Independent joint targets

TT344 did not pass its own two-metric advancement rule. This is a separately sealed rate hypothesis using the same frozen all-transition parameters. Test all eight new TT340 original ordinary-live launches with one preassigned nine-clock window per release, chosen in TT344 before any response trials. All eight windows qualified and all recorded exact signed commands reproduced their physically attained (q,dot q) to the saved numerical precision. The comparison shares one exact native action prefix per start, restores the issued reference, and uses a serial checked TT341 worker. The q-only ablation drops the rate-error objective altogether, without setting the target rate to zero or changing the plant. [Plan](endpoint-protocol.json) · [Raw native endpoints](endpoints/)

| Test controller | Median position RMS, rad | Median terminal rate RMS, rad/s |
|---|---:|---:|
| Plain servo with the same goals | .02025 | 1.325 |
| Learned response, q-only | .02503 | 1.392 |
| Learned response, q + signed rate | .02762 | .543 |

The rate objective lowered terminal rate error by 59.0% against servo and 61.0% against q-only, with seven wins against both in eight paired trials. The position tradeoff remains. The 32 short physical branches and eight shared prefixes cost 29.31 inclusive CPU seconds and 31.08 wall seconds. The all-source optimizer used 7.82 ms p95 CPU per controller clock, excluding native simulation and camera processing.

## Public motion goals and physical comparison

There were 98 earlier official receive–own-score–far-answer intervals among the independent original acquisition releases. The preexisting optical deflection reader and near simultaneous own encoders produced 96 joint pose/rate records from 13 of those releases. The goal timestamps came from actor-selected stereo around the observed change in ball motion and the public score sequence. They did not use true hit clocks, positions, or a rewarded record from any tested release. The selector uses the current and previous ordinary camera estimates after a real legal receive, predicts the next 6–12-clock depth and accepts only an optically and mechanically local demonstrated phase. It has no release ID feature or future sample. The diagnostic reuses the actual public camera prefix and then replans from fresh actual encoders. It consumes no historical camera values after the intervention. It is a scoped recorded-prefix treatment, not a claim about a continuously running player. [Source ledger and public goals](paid-goals.json) · [Predeclared physical assignment](physical-protocol.json)

All three known touched failures from the eight TT340 ordinary points are included. The 3397/2 failure had no eligible target (nearest 2.77 vs the fixed 1.8 input radius, with a .66 rad joint gap), so it stays a no-treatment miss. The two eligible faults and the independent paid 6723 control share exact starting physics, public activation, and goals across controllers. Stock reissues the original signed action tape and matches its measured joint encoders, original hit and separation, native ledger through the readout, and legal score. The two new arms differ only by whether there is a rate goal term. Both continue the final command for two clocks, then hold their actual reference and let the ordinary far arm play. None of the physical motion or contact audit quantities below goes back into the policy. A new success would have required both a near legal landing and a real powered far legal answer under q+rate but not q-only, with the stock paid control retained. [Native departure receipts](departures/)

| Known launch and receive | Stock / q-only / q+rate outgoing ball y, m/s | q-only → q+rate terminal rate RMS, rad/s | q-only → q+rate contact radius | New paid + powered answer? |
|---|---|---:|---:|---|
| 3397/2 touched fault | −2.102 / abstain / abstain | — | — | No |
| 10400/11 touched fault | −3.848 / +.071 / −1.102 | 1.632 → 1.017 | 68.1 → 71.8 mm | No |
| 10871/15 touched fault | +1.447 / −.573 / −.875 | 3.002 → .979 | 75.6 → 74.3 mm | No |
| 6723/0 paid control | +3.366 / +3.379 / +3.663 | .637 → .581 | 43.1 → 36.0 mm | Both preserved |

On 10871 the q+rate intervention increased the actual paddle-surface forward y velocity from −.692 to +.794 m/s, yet outgoing ball y stayed negative. The achieved rate deadline was only 4.2 ms after the observed contact, but the ball still struck near the edge of a roughly 76 mm radius blade. On 10400 the rate deadline preceded measured impact by 22.9 ms and contact was also near the edge. On paid 6723 the rate target was within 2.1 ms of impact and the impact was well inboard. With both learned roles paid, 6723 establishes preservation and real signed motion authority, not a new win attributable to the rate term. The q+rate solution also changes the position path. These comparisons do not isolate the impulse effect of an otherwise identical face motion or show that pace is generally unimportant. They falsify rate correction alone as a rescue for these two achieved rim strikes. The prior body/ball alignment remains the likely useful constraint.

The physical stage used 30.31 inclusive CPU seconds. Applied q+rate solves used 6.18 ms p95 CPU across 27 controls. No hidden ball or blade state guided an action, no whole-point training was added, and the earlier proposed untouched release reserve was not used. No parameter sweep or later branch ran after scoring these prescheduled trials.

The [startup manifest](endpoint-startup-draft.json) preserves the first attempt. It exited on a missing empty inverse-table argument after only a factual replay of the first endpoint. There was no changed native motor receipt or observed treatment result. Passing the empty table to the original servo resolved the error without changing the roster, thresholds, optimizer, or controls.

```sh
export PYTHONPATH=.:src MUJOCO_GL=disable
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt347_rate_endpoints
python -m scripts.experimental.tt347_departure_rate run
```
