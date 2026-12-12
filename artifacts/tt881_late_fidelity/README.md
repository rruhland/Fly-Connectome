# Two extra readings do not improve the practice model

[Design](protocol.json) · [Matched grades](summary.json) · [Implementation](../../scripts/experimental/tt881_late_fidelity.py)

Reconstruct all 133 unchanged TT880 movements and require the full original nominal grades at +10 to match. Synchronize the same model two ticks later with the additional camera and encoder observations. Keep the eight remaining feedback drives and hold the reference after them. The earlier grade stands when the later reading is ineligible. Contact timing is used here only to diagnose whether a change could happen in time.

The new procedure applied on 132 shots. Both procedures missed two real faults. False rejections of real wins increased from nine to eleven. The new grades corrected four errors with contact at least two ticks away but worsened overall fidelity. Stop. Cost 27.2 CPU seconds.

Run `python -m scripts.experimental.tt881_late_fidelity run`.
