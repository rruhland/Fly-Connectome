# Isolating wrist-only measurement errors

[TT1120](../../scripts/experimental/tt1120_wrist_audit.py) reissued the first 120 controls or point end of the two original TT1051 practice paths and eight historical trajectories, then every command of the six TT1052 wrist-only points. All six earlier wrist image hashes, estimates, encoder traces and grading labels matched. The table-tennis wrist estimator supplied 111/116 incoming estimates on the eight historical TT1051 paths and 170/192 on TT1052. Velocity errors at the 90th percentile reached 4.11 and 3.49 m/s respectively.

Each [record](records.json.gz) contains a public silhouette and encoder-derived camera pose for each even tick, or a missing sight. The separate grade field contains the old wrist estimate and physical diagnostic for evaluation. The orientation comes from the [two earlier practice paths](../tt1051_wrist_course/README.md). The tracker reads no native labels.

[Protocol](protocol.json) · [Summary](summary.json) · [Next pilot](../tt1122_wrist_pilot/README.md) · [Complete historical comparison](../tt1124_wrist_transfer/README.md)
