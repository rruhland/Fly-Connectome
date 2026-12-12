# Extrapolating past demonstrated lateral positions

[Protocol](protocol.json) · [Grades](summary.json) · [Code](../../scripts/experimental/tt912_wing_extrapolation.py)

TT822 interpolates nine phase-aligned teacher drives with positive weights. Estimate the lateral slope at each camera observation after registration and extrapolate the drive to the current crossing. On the TT911 historical specialist subset the original graded 30/49 versus 31 for local affine and 26 for reversed slope. Gain five and lose four. Net changes across the four panels were +2, −2, 0 and +1. Stop before native trials.

Run `python -m scripts.experimental.tt912_wing_extrapolation run`.
