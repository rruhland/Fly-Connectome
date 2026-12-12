# Geometric support on the low course

[Plan](protocol.json) · [Scores](summary.json) · [Source](../../scripts/experimental/tt967_preparation.py)

TT40's geometric search on physical flights found at least one clearance-screened target pose for all ten untouched failures and all seven paid controls. At the start of the stored 14-packet history, at least one pose on each approach required less joint-reference travel than could be issued by the sampled impact time. The largest such minimum was 89% of available travel for failures and 43% for paid controls.

The search uses physical state for diagnosis. It allows the reference to move at full rate, ignores tracking lag and does not prove impact speed, contact quality, dynamic reach, clearance in motion or a legal stroke. All deliveries stay eligible. No early recovery change was justified by this screen alone.

Run the module with `run 0`, `run 1` and `report`.
