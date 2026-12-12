# Fast training comparisons from archived public readings

**The retrospective model identified 47/47 actual student returns and 14/15 faults.** On the 15 faults its cost favored the teacher's actual finish every time. Of 62 successful teacher continuations, it marked 60 legal. Student balanced accuracy was 96.7%. Use this method to screen physical changes during training.

At the TT638 handoff after ten teacher commands, warm a separate nominal body with 24 earlier public encoder and tracking-reference readings. Supply the camera's current ball estimate. Omit unobserved spin. Use the actual issued motor rates for each finish to reconstruct the next 21 target references, then hold the last reference. Both branches begin from the same estimate. The original native results serve only as labels.

Reconstruction and scoring took 2.52 CPU seconds for 62 states and 124 alternatives, excluding setup and reading the archive. The full live acquisition cost 177 seconds. This shortcut requires a proposed future movement. It cannot predict the actions a feedback controller will choose on a changed trajectory and cannot certify physical returns. It is never called by a deployed policy.

[Protocol](protocol.json) · [Comparison](summary.json) · [Implementation](../../scripts/experimental/tt639_archive_model.py)

```bash
python -m scripts.experimental.tt639_archive_model run
```
