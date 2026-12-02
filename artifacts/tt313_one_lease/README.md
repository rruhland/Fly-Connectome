# TT313 · One simulated replan was too slow and did not improve held choices

The one-lease forecast increased held departure error from **.817 to 1.046 m/s** against own stereo. It did not qualify a different first movement on any held game. Two-candidate extra latency was **650 ms p95**, over ten times the prespecified 60 ms ceiling. No active comparison started and no controller changed. [Sealed scope and gate](protocol.json) · [Every judged opportunity](results.json)

## What the forecast actually does

It takes the ordinary five-control lease seriously. Each of at most two existing legal finalists drives an isolated copy of the **camera/encoder-initialized** model through the first five truly clipped controls. The next synthetic stereoposition comes from that nominal flight at the original 30 Hz sensing clocks. A cloned fit history processes those positions. Encoder and reference packets come from the same isolated self-motion. The real stock controller searches once on that conditional input, with exact own bank and RNG cloned. That one newly nominated full suffix estimates the departure. If no legal next candidate exists, the forecast abstains. It does not silently reuse later real controls or a future true state. [Virtual observation and controller](../../scripts/experimental/tt313_one_lease.py)

The packet is an optimistic surrogate rather than a simulated RGB image. It cannot predict camera occlusion and its synthetic position and provisional velocity reflect only the current nominal ball belief. There is still a full-tape assumption after the one simulated replan. TT310 showed real strokes can replan more than once. The entire shadow operation leaves already issued controls alone. Every replayed decision, issued prefix and native event prefix agrees with its untouched archive. [Fixed held replay](../../scripts/experimental/tt313_shadow_forecast.py) · [TT310 measured model diagnosis](../tt310_issued_forecast/README.md)

## Development and independent check

No parameters were selected by the two TT310 reactions. On 9046, one virtual replan reduced individual native departure errors from 1.007/1.029 to .767/.442 m/s. It did **not** recover the paired forward sign. The nominal +.637 m/s narrowed to +.015 m/s, still opposed to −.260 native and −.254 from ordinary stereo. The oracle backtest in TT310 got the sign only after supplying the actual issued suffix, which is not available to the actor. Both 12756 regimes correctly predicted an empty legal slate at the next clock, but the untouched real policy recovered at subsequent clocks and both eventually paid. Abstention is not a failed native receive or a correct future score prediction. [All five development receipts](results.json)

All eleven separately archived TT297 FIFO invitations were counted. Three did not produce a legal opening. Of the eight that did, two had no accepted nominal plan at the prespecified lead. Those actual losses, 15017 and 6043, are important failures that this reranker cannot even address. The other six had paired real optical departures, including the touched fault on 9386.

| Held six paired optical/native departures | Full-tape forecast | One simulated replan |
| --- | ---: | ---: |
| Mean real native departure error | .806 m/s | 1.040 m/s |
| Mean own-stereo departure error | .817 m/s | 1.046 m/s |
| Own-stereo error p90 | 1.640 m/s | 2.416 m/s |

On the five paid controls alone, mean native error improved from .726 to .597 m/s. The touched miss is why that would be a misleading headline. On 9386 the forecast error on the actual failed shot rose from 1.206 to 3.255 m/s. Even the optimistic second search still saw only one viable original nomination in this case, with a roughly 74 mm patch on the blade. It made the wrong lateral exit more extreme (−1.09 m/s versus the real +.77 m/s). The four held two-finalist slates yielded no new qualified action. [9386 measured failure and virtual branches](held-9386-fifo.json.gz) · [All held scores and support](results.json)

Extra computation came principally from the repeated original search, not from bookkeeping. As a local sanity check, eight isolated snapshot copies per primitive had median costs .61 ms for the model, .42/.38 ms for the two data copies and 1.36 ms for a five-tick body update. The repeated ordinary per-decision search in the original logs already averages roughly 200–250 CPU ms where it activates. Reusing allocations is useful but cannot make two such searches inexpensive on the tested one-worker configuration. This isolates a computational dependency rather than claiming a hardware-independent latency bound.

## What to pursue, if this line is reopened

Use a cheap empirical estimate of **remaining ability to enter a timely legal action** from the next public joint and flight packet. Log the first issued lease, observed next encoder/reference and independent camera history, whether the stock continuation had real control authority and ended in a legal and answered return, and whether its departure was actually visible. Fit a small per-release balanced lookup or regularized linear value and compare it with both stock position/lease cost and a context-free next-slate rate. At run time, evaluate over public predictions of what the first five controls can reach. If bounds cross bounce/face uncertainty or the training has no comparable exercised first-lease paths, keep the incumbent. This needs actual diverse controls with their observed consequences, not scores attached to unissued branches. TT305 offered only one exactly matched material outgoing contrast, and TT221 showed why useful-looking optical evidence alone need not improve a subsequent return. For an empty original slate like 6043, distinct physically supported proposal generation remains a separate prerequisite. [TT305 actual candidate support](../tt305_weak_choice_calibration/README.md) · [TT221 held control](../tt221_local_boundary/README.md)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt313_shadow_forecast run
python -m scripts.experimental.tt313_shadow_report
python -m pytest -q tests/test_tt313_one_lease.py
```
