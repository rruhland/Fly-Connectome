# Does better arm prediction give better stroke tracking?

**Stop this controller.** Refitting feedback gains along each successful stroke lost five more returns than it gained. The improved prediction in TT689 did not yield better tracking.

| Feedback on 133 strokes after a change of preparation | Legal | Gains | Losses | Capped departure error, m/s | Four-tick angle RMS, mrad |
|---|---:|---:|---:|---:|---:|
| TT655 unchanged | 119 | 0 | 0 | 0.836 | 64.5 |
| Fixed gain around attained commands | 121 | 3 | 1 | 0.783 | 59.2 |
| Time-dependent gains around attained commands | 114 | 5 | 10 | 0.812 | 65.7 |

Use the original successful TT655 arm trajectory before changing the preparation to TT669 as in TT685. Refit TT689 on the 43 TT655 training sources outside both TT643 assessment panels. At each original time step apply 20 symmetric pairs of finite changes to the posture and command inputs of that learned response. From the resulting local matrices, compute gains offline by linear quadratic regulation. The same penalty weights and infinite-horizon terminal cost reproduce TT655 for a constant response. The anchored control uses TT655's fixed gain around the same clipped commands.

The changed arm acts by applying each gain to its measured deviation from the supplied reference. All 133 unchanged legal labels and departure errors reproduce TT685. These are isolated training trials with the original successful trajectory supplied. Fitting used 3.2 CPU seconds and grading took 54.2, including repeated prefixes to reconstruct encoder feedback.

[Protocol](protocol.json) · [Results](summary.json) · [Response fit](fit.npz) · [Implementation](../../scripts/experimental/tt691_scheduled_tracking.py)

```bash
m=scripts.experimental.tt691_scheduled_tracking
python -m "$m" design
for i in 0 1 2 3; do python -m "$m" "$i" & done
wait
python -m "$m" report
```
