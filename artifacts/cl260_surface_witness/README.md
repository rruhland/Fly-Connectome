# CL260 · Full replay confirms the short returns

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/surface_witness.py) · [Independent checks](../../scripts/continual/surface_witness_score.py) · [Results](results.json)

Replay from launch with external stereo rendering and original physical commands to the first earned cue. Confirm the current optical packet and encoders. Change only the physical table to muted, issue the [CL259](../cl259_rebound/README.md) informed movement and score the resulting shot with the live native engine. Use the first four qualifying launches per group. All eight post-bounce states matched the compiled trajectory at a shared pre-contact time to 1e−9. All contacts and awards agreed.

**Eight contacts, one legal return.** Six bounced on the arm's own half. Four of those left the blade with upward velocity below 1.3 m/s. The other two exceeded 3.8 m/s vertically but left at only 1.48 and 2.11 m/s toward the opponent. The remaining fault hit the camera foot after departing back toward the arm. This sample gives no evidence on visibility after a missed contact.

The rendered camera sequence produced a CL223 measurement before contact in every case. Relative to the regular table reference the projected height at the receive plane was lower on all eight by a median 98.6 mm. Estimated median vertical velocity change there was −.732 m/s. This compares different actions on common incoming trajectories before contact. It is separate from the earlier physical velocity measurement in CL259.

## Sensitivity to the instant of impact

For one 3 m/s vertical approach with a 3 m/s horizontal component on the isolated TT29 surface model, vary the initial height over 32 midpoints within a single 1/480 s solver interval. Measure the vertical speed ratio just after release.

| Surface | Minimum | Median | Maximum |
|---|---:|---:|---:|
| Regular | .839 | .888 | .965 |
| Lively | .892 | .944 | 1.008 |
| Muted | .676 | .724 | .823 |

The isolated test has no arm or policy. The overlapping regular and lively ranges make one release ratio ambiguous. The lively maximum above one is a simulation result and is unsuitable for inferring how a real table behaves. No solver change is proposed for qualification. These data alone cannot apportion the causes of the missed awards.

Use python -m scripts.continual.surface_witness for uncaptured groups and python -m scripts.continual.surface_witness_score in the CL161 environment. 45.21 worker CPU seconds.
