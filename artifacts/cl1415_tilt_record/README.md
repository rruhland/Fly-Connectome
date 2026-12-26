# CL1415 · Recover flight corrections from numeric Ready observations

[Protocol](PROTOCOL.md) · [Reader](../../scripts/continual/tilt_record.py) · [Verification](../../scripts/continual/tilt_record_score.py) · [Results](results.json)

**Saved observations preserve the lessons well in simulation, but they do not capture the initial wrist alignment and later grip changes.** Each lesson combines relative horizontal ball motion between two visible lows (or a supported partial arc), a separate estimate of incoming motion, and the arm pitch measured at the forecast first contact. All refer to public observations. A visible low is an image event and can occur without contact.

| Ready v3 simulation exports | CL1412 changing grip | CL1414 fixed grip, posterior |
|---|---:|---:|
| Offers / active | 96 / 93 | 32 / 31 |
| Pitch forecasts matching original within 0.000001° | 93 | 31 |
| Recovered lessons, complete + partial | 86 + 5 | 30 + 1 |
| Missing / spurious lessons | 0 / 0 | 0 / 0 |
| Mean adjustment error at 32 / 56 / 80 ms lookback | .232 / .159 / .097° | .238 / .160 / .115° |
| Worst adjustment error at 56 ms | 1.455° | 1.743° |
| Later activations | 83 | 27 |
| Preparation discrepancy with supplied alignment every drop | .108° | .116° |
| With initial alignment only | 3.258° | .134° |
| Relative to first activation reference, without alignment | 3.342° | .162° |

The 56 ms default approximates the time the original release tracker started following descent, measured backward from the activation image. It need not agree frame for frame. The recorded activation, resting blade survey, camera marks, wrist timestamps and joint readings are inputs. The public Desk 65 CSV omits raw centers and absolute references. It cannot support this check. The same memory smooths completed errors relative to the first activation target. Use separate sessions after a camera or grip change. The simulated history already includes earlier alignment. Small discrepancy on the fixed grip may simply reflect a good starting reference. [CL1416](../cl1416_still_start/README.md) changes the actual startup in simulation.

Run `python -m scripts.continual.tilt_record artifacts/cl1300_ready_feedback/example` or replace the example folder with a single chronological session of non-demo Ready v3 JSON files. Output is a diagnostic only. Each prior uses earlier drops. The inferred bias combines the release, spin, camera and arm. Never use these values as motor commands. Run `python -m scripts.continual.tilt_record_score` for the scored simulation comparison. CPU 6.82 s.
