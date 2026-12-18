# CL585 · Locate the missing early track

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/view_check.py) · [Verifier](../../scripts/continual/view_check_score.py) · [Evidence](results.json) · [Tests](../../tests/test_return_pace.py)

The external view saw all four early sightings in each simulated release. The wrist counts were 3, 4, 4, 4, 0 and 1. Both views saw all of the following four on every rig. The two shifted failures line up with an early wrist blind spot. These data cannot separate framing, clipping, occlusion and detector errors. No deadline changes.

The new [file-only check](../so101_first_drop/REAL_TRIAL.md) screens stationary positive and empty RGB pairs by view. Tests include synthetic color disks, missing candidates, background false positives and symlinks. The moving simulations lack empty-scene controls. Neither clean detections nor plausible motion certify a release.

Primary implemented and verified this study. CPU seconds reported by the study were 11.56.

Use the complete simulated CL466 captures and CL524 settings, including the local WRIST_PROFILE for CL584–585. Run `python -m scripts.continual.view_check_score /private/center /private/changed`.
