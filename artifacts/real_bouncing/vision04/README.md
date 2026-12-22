# Vision 04 · Fixed and moving view

Run `python -m scripts.bouncing.wrist_score dev` with the
[Control 01 environment](../control01/README.md). See the [design](PROTOCOL.md)
and [trial records](dev.json). The TT1061 wrist moves with actual measured
joint readings during play. TT1065 supplies the learned rotary basis, TT1050
the silhouette center correction and TT1061 the sphere size inversion.
The learned camera fit gets blade centers and ball silhouettes on 32 probe
releases, with 90 blade correspondences and 127 image pairs. No simulator
camera matrix or ball state enters fitting.

| Estimate | Available frames | Median / p90 difference (mm) | Flight counts |
| --- | ---: | ---: | --- |
| Table | 64/64 | 14.12 / 19.03 | 16, 16, 16, 3 |
| Wrist | 52/64 | 11.87 / 16.20 | Untested alone |
| Paired with fallback | 64/64 | 14.37 / 16.64 | 16, 16, 16, 16 |

Distance is measured on the 52 frames where a separately registered hybrid
estimate was available. Twelve frames clipped. Fallback quality during those
gaps is unknown. Fused operation reached the six-second cap on all four
trials. It passed the development screen. The 13-flight gain is all on one
seed. The fitted wrist focal length hit the lower search bound. This can
indicate poor geometric identification. The result needs replication with
new movements and timing. No claims about the real wrist profile follow.
