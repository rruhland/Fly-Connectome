# Fresh online test of the transferred adjustment

[Preassignment](protocol.json) · [Runner](../../scripts/experimental/tt892_fresh_adjustment.py)

The TT872 player continues from its own 24th game with TT888's fitted movement adjustment. Timing and left-movement selection learn on actual awards. The correction table is fixed from TT886. No TT889 updates. No matched practice or planning in deployment.

All 24 primary games run live and in order under TT478, with compact and lateral launches alternating. A partner miss preserves the score, serving adds nothing, and only an arm fault terminates the streak. Require median at least 30 and at most one immediate failure. Measure physical reply rate against 99%, inspect actual workspace and independently verify a primary 100 with native commands and CAD if available. Confirmation requires a larger fresh roster.

Use `python -m scripts.experimental.tt892_fresh_adjustment carry 0`. For controls use locked, cold, reset, previous and stock with the desired worker number and `follow`. Previous uses the same online TT872 state without the adjustment. Stock is TT553. Audit via `audit carry 24` and each control, then `report`. Run `witness` followed by the zero-based index for replay.
