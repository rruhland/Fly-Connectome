# CL389 · Active joint calibration before the opening cue

[Preregistered gate](PROTOCOL.md) · [Estimator](../../scripts/continual/active_probe.py) · [Native trial](../../scripts/continual/active_probe_trials.py) · [Data](results.json) · [Tests](../../tests/test_active_probe.py)

**The calibration gate passed, narrowly on the negative change.** With the same ordinary calibration, the inferred correction improved every command tape on the positive change but hurt 17 of 40 on the negative change. These errors compare delivered and requested increments. No strike was attempted.

| Hidden CL324 interface | Unchanged RMS | Calibrated RMS | Tapes helped / hurt | Raw RMS | Exact inverse RMS |
|---|---:|---:|---:|---:|---:|
| Ordinary | 0 | 4.14e−17 | 0 / 0 | .060837 | 0 |
| Positive | .073584 | .040476 | 40 / 0 | .051068 | .005645 |
| Negative | .073821 | .071374 | 23 / 17 | .065938 | .008081 |

The first 12 commands of the CL324 frozen player had a median smallest to largest singular value ratio of 5.8e−17. A single opening supplied little information about how the five axes mix. The new 32-tick probe moves through eight positions whose centered command matrix has five equal singular values. Each new estimate uses eight quantized encoder vectors and an ordinary response measured at the same posture. It has no access to the hidden mapping or delivered references. The scripted excitation tests a way to gather evidence during idle time. It supplies no striking action.

We used five separate 45-control prefixes of CL328 launch 5566. The idle arm matched every archived joint sample through tick 45. The ordinary calibration and ordinary repeat had identical encoder sequences in this deterministic setup, limiting the preservation result. The same 40 separate frozen CL324 sequences, 46 controls each, were used to grade all maps algebraically. Even the supplied exact inverse incurred errors from clipped commands. The uncalibrated readout helped 33 negative tapes but hurt all 40 ordinary ones.

| Probe | First tick staying within two idle counts through tick 45 | Peak absolute delivered command | Smallest sampled clearance |
|---|---:|---:|---:|
| Ordinary calibration and repeat | 38 | .580 | 16.744 mm |
| Positive | 39 | .6135 | 16.645 mm |
| Negative | 37 | .580 | 16.645 mm |

No increment or reference clipping during probes. All five joints matched idle counts at tick 45. Zero CAD violations across 230 sampled control boundaries including the initial states. The closest pair was the shoulder and table. This does not verify clearance between samples or real-world safety. The earliest CL328 opening cue was at tick 45. Slack is unverified on new launches and absent on many in-motion changes.

**Post hoc diagnostic.** [Projecting each estimate onto the nearest orthogonal matrix](../../scripts/continual/active_probe_polar.py) gave .023199 and .032262 RMS on the two changes and improved all 40 tapes on each. Orthogonality is a strong assumption motivated by these synthetic rotations. This comparison used the same data after inspecting errors. Verify on hidden changes with different strengths and nonorthogonal controls before drawing broader conclusions. No evidence yet for continual learning, task transfer or legal returns.

The native worker used 12.72 CPU seconds including imports. Three individual estimator calls took .21, 1.11 and .46 ms for ordinary, positive and negative. No camera or game timing measured. The tests separately recover the maps from encoder records with an intercept, reconstruct the hidden grading transformations and check all per-tape scores. Three tests passed.

From a scratch checkout with CL161 settings, run the following commands. The native trial regenerates the report data with new timings.

```sh
.venv/bin/python -m scripts.continual.active_probe_trials
.venv/bin/python -m pytest -q tests/test_active_probe.py
.venv/bin/python -m scripts.continual.active_probe_polar
```
