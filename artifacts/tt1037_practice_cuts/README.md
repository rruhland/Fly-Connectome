# Reusable prior TT957 practice histories

All **45 of 45** historical native awards reproduced at onset and again six controls later. These were 28 legal returns and 17 faults with unusually distant optical readings at +6. The launch IDs are disjoint from the TT969 practice set. Acquisition of both cuts cost 95 CPU seconds including award checks.

The public array stores the previous control and onset through +8. Each row contains camera state, encoders and references. Slice to the intended decision time. Training at onset uses hindsight to select unusual cases. Only the referee file contains the opaque integration snapshots, bounce flags, logged continuation and legal awards. Use restore with cut index zero for onset and one for +6. Start the 32-command slice of prior at the corresponding offset.

[Protocol](protocol.json) · [Results](summary.json) · [Public readings](public.npz) · [Training referee](referee.npz) · [Script](../../scripts/experimental/tt1037_practice_cuts.py)
