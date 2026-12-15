# CL254 · Opening choices reproduced from the live camera stream

[Protocol](PROTOCOL.md) · [Gate](../../scripts/continual/serve_stream.py) · [Capture](../../scripts/continual/serve_stream_test.py) · [Verification](../../scripts/continual/serve_stream_score.py) · [Results](results.json)

Reissue from launch in native simulation with newly rendered external views. The gate sees the current ball packet, encoder and reference. Its export contains 80 earlier 11-dimensional forecast and joint examples and 80 original success flags, including 17 failures. It receives no launch IDs, future onset times or test outcomes. The first inbound observation above y=.15 m arms the rule. At the incoming crossing it commits to an early movement only if the closest original movement failed. A rejection preserves the stock player through onset. The early alternative starts with the current command and continues smoothly through the normal movement window.

All 64 scheduled cue times, neighbor selections, choices, prefixes, active movements and outcomes matched the earlier [CL251](../cl251_serve_transfer/README.md) and [CL253](../cl253_risk_repeat/README.md) native cuts. Ten substitutions. 60 legal openings. Median improvement over complete games cannot be inferred. [CL255](../cl255_serve_games/PROTOCOL.md) tests fresh starts.

The first implementation required the gripper channel to be exactly zero, including after the arm's stroke. The ordinary controller generates floating-point residue. Use TT1188's bound below 1e−10, retaining the .8 joint bound and action checks. Maximum observed magnitude was 1.04e−15. Completed capture used 209.23 worker CPU seconds. Earlier incomplete checks are excluded.

In the CL161 environment use `python -m scripts.continual.serve_stream_test` for missing groups and `python -m scripts.continual.serve_stream_score`. The practice export is tracked. To regenerate before a clean capture, pass `export` to the test module.
