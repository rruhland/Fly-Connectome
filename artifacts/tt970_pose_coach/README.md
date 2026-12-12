# Geometric proposals on untouched shots

[Plan](protocol.json) · [Results](summary.json) · [Teacher](../../scripts/experimental/tt970_pose_coach.py) · [Runner](../../scripts/experimental/tt970_run.py)

Start at the TT967 fork. Use reference targets and joint velocities from geometric poses as the basis of a new teacher swing. Give the teacher up to four batches of 32 per untouched case. Six cases had a contact and one produced a native legal return. The other four had no contact in any trial. All four favored the forward positive-face pose by minimal reference travel. Candidate screening used TT29 and may undercount net cords.

The initial run saved a case on each worker before stopping at the next snapshot because opponent records from earlier games were still present. The runner now scopes opponent tracking to one point per snapshot. Both first results were retained with the original protocol. Use `python -m scripts.experimental.tt970_run 0` and `1` then `python -m scripts.experimental.tt970_pose_coach report`.
