# CL085 · Estimate a changed racket from ordinary table play

[Protocol](PROTOCOL.md) · [Sensor](../../scripts/continual/table_impulse.py) · [Scoring](../../scripts/continual/table_impulse_score.py) · [Results](results.json) · [First drops](../cl086_table_drop/README.md)

**Keep the median of available estimates over four starts.** On the first uncorrected opening, three of four tools had a usable reading. The first tool had none, so a guarantee after one opening failed. After four complete starts per tool, all four had the correct sign and median absolute error was .00849 rad, about .49°. These are the four attachments simulated in CL075. Native labels entered only after the readings were archived.

| Tool angle in rad | First opening | Four starts | Readings from wins | Readings from faults |
|---:|---:|---:|---:|---:|
| +.08 | 0 fallback | +.07065 | 7 | 0 |
| −.08 | −.07629 | −.07237 | 5 | 2 |
| +.16 | +.15410 | +.15480 | 1 | 4 |
| −.16 | −.15341 | −.14840 | 2 | 3 |

After an incoming stroke, [CL084](../cl084_face_entry/README.md) estimates first entry from public ball tracks and interpolates the encoders there. Use the incoming camera velocity and the first observed outgoing velocity with a gravity correction for elapsed time. As in CL073, project the velocity change onto the learned blade normal and its wrist-roll derivative. The angle is ambiguous by half a turn. Use the nearest solution clipped to ±.24 rad. This assumes most of the impulse is normal to the racket. The estimates use no direct image of the tool beyond the earlier mount registration. They require a visible outgoing track.

| Game archive | Contacts detected | False on misses | Usable angle readings / shots | Median angle error per reading |
|---|---:|---:|---:|---:|
| Uncorrected | 24/27 | 0/5 | 24/32 | .00896 rad |
| Prior drop correction | 28/30 | 1/14 | 27/44 | .00463 rad |
| Direction correction | 35/40 | 0/10 | 33/50 | .00410 rad |
| Neutral CL065 | 26/28 | 0/13 | 21/41 | .00584 rad |
| Changed CL064 wing strokes | 0/0 | 0/4 | 0/4 | — |

On the primary uncorrected group, detection on opening contacts was 15/16 and on earned contacts 9/11. Nine of 16 arm faults supplied an estimate. Median absolute contact timing error was .125 control intervals. Error against native distance from the contact point to blade center was 6.95 mm. This 3D measure includes blade thickness. Errors in the table are conditional on a usable reading, and already compensated games share tools and starts. All four wing strokes missed, so that movement family remains unvalidated on contacts. The main comparison used the uncorrected games only. Extraction took .75 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.table_impulse
.venv/bin/python -m scripts.continual.table_impulse_score
.venv/bin/python -m pytest -q tests/test_table_impulse.py
```
