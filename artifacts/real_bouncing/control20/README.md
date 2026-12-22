# Control 20 · Does rechecking saved motor learning improve bouncing?

[Protocol](PROTOCOL.md) · [Learner](../../../scripts/continual/bounce_recall.py)
· [Experiment](../../../scripts/bouncing/recall_score.py)
· [Practice log audit](../../../scripts/bouncing/recall_report.py)

A saved motor model can better explain a measured movement and still
produce a worse bounce. Under switching physics, recall lost 20 rises
against fresh despite reducing the command reconstruction error on all
five resumed drops. Leave Ready unchanged. The new audit can check
whether a real checkpoint explains subsequent arm movements.

## Experiment

Two CL694 competitive inverses learn from exactly the same acknowledged
targets and encoder readings. One begins each drop with the original
table fit. The other retains all completed motor statistics. The learner
records both sets of coefficients at acknowledgement. When the measured
endpoint arrives it uses those recorded coefficients to reconstruct
the issued increment. A per-horizon weight gives the saved model influence
only after a measured reduction in error. It resets every release. This
extends [Control 17](../control17/README.md) by learning which fit to use
on the current attempt. It leaves the five continuous joint outputs,
optical PAN corrections and Sandbox limits intact.

The [development runs](mixed.json) reproduced every fresh and carry
field from Control 17, including rise sequences and first differences.
Fresh scored 62, carry 52, recall 53 and shifted 53. Repeating after
retaining diagnostic counters on optical expiry changed only two cold
readout records. The held test used separate histories for each condition
and each panel. Switch kept motor history across physics changes. Each
regime used a fresh camera fit. The table camera turned during each drop.

| Method | [Nominal](nominal.json) | [Load](load.json) | [Switch](switch.json) | Total | First 1.5 s | 12–20 cm | Height MAE, mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh online | 40 | 32 | 77 | 149 | 51 | 95 | 34.98 |
| Full carry | 54 | 35 | 55 | 144 | 50 | 88 | 35.31 |
| Recall | 59 | 38 | 57 | 154 | 51 | 97 | 35.24 |
| Shifted weights | 40 | 35 | 76 | 151 | 51 | 91 | 36.68 |
| Frozen PAN | 38 | 39 | 65 | 142 | 51 | 93 | 32.95 |
| Cold recall | 25 | 13 | 27 | 65 | 51 | 30 | 49.69 |
| Original CL694 | 4 | 4 | 6 | 14 | 14 | 14 | 17.35 |

Every warm learner produced the same first-drop targets and rises as
fresh on each panel. The earliest difference from fresh occurred at
exchange 21 with carry, 27 with recall and 51 with shifted weights,
indexed from zero including the stationary prefix. Shifted assigns
transfer weights half a bank away while keeping all motor observations
aligned. Original CL694 has no PAN correction and each release earned
just one rise. Its small height error covers those first rises alone.

| Recall vs | Wins | Ties | Losses | Gain | Without best gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh | 6 | 3 | 5 | +5 | −4 |
| Full carry | 5 | 6 | 3 | +10 | +3 |
| Shifted | 6 | 3 | 5 | +3 | −6 |
| Frozen | 6 | 3 | 5 | +12 | +3 |

Recall improved on all three resumed nominal drops. On 17404 and
17406 it lost nine rises each vs fresh. The benefit against fresh and
shifted did not survive removing the best gain. No deployment or
replication claim. In the JSON, `trace` describes the competitive fit
within the persistent learner. `readouts` describes the additional
transfer weight. Its squared errors are ordered fresh, saved, blend.

## Does the prediction gain depend on who chooses movements?

On recall's own 11 resumed trajectories, root mean squared error was
1.443 encoder counts for fresh, 1.388 saved and 1.393 blended across
142,615 joint and horizon pairs. All 11 had lower blended errors than
fresh. These are reconstructions of the acknowledged joint increment
given the subsequent measured displacement and velocity. They do not
predict the next ball trajectory.

For the [diagnostic](../../../scripts/bouncing/recall_frozen.py), frozen
PAN chose every command. Its score, exact rise heights and other
simulator results reproduced for all 14 drops. Both shadow fits learned
from that controller's movements only. Saved history came from earlier
frozen trajectories. This reuses the [nominal](frozen/nominal.json),
[load](frozen/load.json) and [switch](frozen/switch.json) releases.
Exclude the three first drops, which have no prior progress.

| Joint and horizon subset | Pairs | Fresh RMS | Saved RMS | Blended RMS |
| --- | ---: | ---: | ---: | ---: |
| All | 117,975 | 1.574 | 1.535 | 1.539 |
| 33–233 ms | 40,425 | 1.540 | 1.468 | 1.472 |
| Nonzero increment | 43,948 | 2.567 | 2.503 | 2.510 |
| Held target | 74,027 | 0.187 | 0.188 | 0.189 |

Saved and blended each beat fresh on moving joints on all 11 resumed
drops. The overall error on held targets rose slightly. The gain on
the frozen trajectories rules out dependence on recall choosing its
own commands in this test. The evidence supports retaining body
statistics. It also shows why weighting commands by inverse fit alone
can fail. A useful next test would measure whether a changed command
improves a subsequent optical outcome such as lateral return to the
blade, especially at a physics switch. No physical releases were used.

## Reproduction

Run in the [Windows simulation environment](../vision09/README.md).

```powershell
python -m scripts.bouncing.recall_score mixed
python -m scripts.bouncing.recall_score nominal load switch
python -m scripts.bouncing.recall_frozen nominal load switch
python -m pytest -q tests/test_bounce_recall.py tests/test_bounce_compete.py tests/test_bounce_ready.py
```

To audit numeric PAN or SWEEP logs use the [practice instructions](../../../REAL_BOUNCING.md).
The audit reconstructs the entire persistent fit and checks all arrays
and counters against the original verified replay. Rehearsals covered
optical loss, manual return, restart and isolated comparisons for both
trackers. No replay opens a serial device.
