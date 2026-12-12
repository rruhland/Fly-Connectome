# Binary practice awards with playable net cords

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt948_practice_award.py)

In the isolated TT947 evaluator, retain net contact physics and wait for the actual landing. End the trial at a qualifying far-side bounce without grading the subsequent trajectory toward the partner. Compile this change only in the temporary feedback evaluator. The original planning cost, the native court and all benchmark files remain unchanged.

All 29 original feedback movements now agree with the live awards. All 39 recorded commands from the wrist comparison agree, including the successful correction and the regression in mixed play. These 39 include original actions and therefore overlap with the 29. The two earlier false losses, TT894 index 7 leg 1 and TT919 index 13 leg 12, both touched the net before the legal bounce. Total time was 74 CPU seconds including prefix replay. Validation covers these arrivals and actions only. The isolated rally has no reactive far-side interception after the learner strikes. A policy still requires separate native play.

Run `python -m scripts.experimental.tt948_practice_award run 0` using slots 0, 1 and 2, then `report`.
