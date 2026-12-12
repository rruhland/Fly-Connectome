# Forty seconds on different drive and flight dynamics

Each condition began with table tennis camera calibration and a single unseen release, matched across players. No earlier paddle-bounce updates were loaded. The [two simulation settings](../tt1141_neutral_drive/README.md) model held and quantized requests, joint-dependent lost motion, lag and time-varying airflow. Their dynamics were already tested in [short runs](../tt1145_unseen_dynamics/README.md). Both retain MuJoCo and share the same corrected 134° camera assembly and known ball size.

| Response model | Geared | Draft |
|---|---:|---:|
| Table experience, online | 125+ | 126+ |
| Table experience, fixed | 38 | 116+ |
| Nominal model, online | 1 | 1 |

Plus signs mark survival at 40 seconds. On geared the fixed model hit the rim or underside at tick 839. Both learned-prior players survived draft. A higher count can result from shorter flights. Both nominal trials ended early. The nominal arm uses a rough generic tangent, zero learned phase delay and initial rebound coefficient 0.5. Its wrist registration is still learned. Removing three priors at once cannot identify the contribution of each.

Every player received wrist RGB at 60 Hz, current encoders and target, and the same task goal. The [analysis](../../scripts/experimental/tt1146_long_wrist.py) regenerated the actions using recorded optical measurements and independently reissued commands, compared internal force and drive hashes, reconstructed 407 flight awards and checked blade clearance above 2.48 mm. The flight estimate can update on a reversal before a qualifying apex is reached. In the 125 run there were 126 updates. Only the referee awards count.

This shows a benefit of adaptation on one geared drop. [Four further pairs](../tt1147_geared_pairs/README.md) did not replicate a consistent benefit. No real equipment was measured.

[Plan](protocol.json) · [All six results](summary.json)
