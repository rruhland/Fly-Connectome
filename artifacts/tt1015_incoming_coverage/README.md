# How much of the mixed court received an attainable shot?

The TT957 and TT969 prior games together produced actual blade contacts in **40 of 67** sampled cells, with legal returns in **34**. Allowing each incoming ball one location supported by either a touch or an independent TT273 patch before contact raises the maximum coverage to **45**. In the longer TT905 standard run the same allowance leaves the count at 31. Earlier measured opportunities thus add at most five cells in mixed play.

| Complete historical starts | Deliveries | Arm legal | Powered answers | Touch cells | Won cells | Distinct possible cells |
|---|---:|---:|---:|---:|---:|---:|
| TT905 carry, 48 | 2,978 | 2,930 | 2,923 | 31 | 30 | 31 |
| TT957, 24 | 124 | 100 | 99 | 31 | 28 | 36 |
| TT969 prior, 24 | 142 | 118 | 118 | 32 | 28 | 37 |
| Both mixed groups, 48 | 266 | 218 | 217 | 40 | 34 | 45 |
| TT962 focused low, 12 | 66 | 54 | 54 | 20 | 20 | 22 |

## Actual delivery and reach

Of 217 earned replies in the mixed groups, 43 were ordinary requests. **75 of the remaining 174** fell back to the ordinary target. The arm returned 68 of those 75, and 65 of 99 when an expanded option was actually selected. Of 26 committed forward-low shots, eight produced contact below a metre and five had no blade contact. Of 16 pooled-high commitments, 12 crossed a timed high patch before impact, while eight produced high touches. A target label alone does not establish a high or low strike.

For each flight, start from the recorded table separation after the legal near bounce. Integrate the regulation drag, lift, spin decay and gravity at 480 Hz up to the last step **before** touch or termination. All 3,310 trajectories reproduced the pre-event position within 2 × 10⁻¹⁵ m. The incoming velocity agreed within 6 × 10⁻¹⁵ m/s wherever recorded. These are free-flight reconstructions from historical events. They require no new arm commands and provide no input to the player.

Use the existing TT273 scan including timing, depth, approach direction, speed and independently attained disk radius. A maximum bipartite matching assigns at most one TT272 lateral-height cell to each delivery, through either an actual contact or a TT273 crossing. This is a bound for the recorded paths and these specific witnesses only. It excludes hypothetical continuations after contact and merges depth in the 67-cell projection. It does not establish whether the arm can return a ball from that earlier position. Thirteen mixed cells had touches from five or more starts and at least 90% legal returns, compared with 23 on standard.

For a miss lacking TT273 evidence, also check the TT256 core and TT261 sector atlases, without crediting extra grid cells. Nine of the ten mixed misses had some timing-matched reach evidence. Launch 3321 leg 6 in TT969 had none and ended on the camera foot. Its failure stays in every total. No absence of a sampled witness proves physical impossibility.

[Measurements and input hashes](summary.json) · [Per-ball evidence](witnesses.json.gz) · [Analysis](../../scripts/experimental/tt1015_incoming_coverage.py) · [Second-option trial](../tt1016_second_option/README.md)

Run `python -m scripts.experimental.tt1015_incoming_coverage` from the repository root.
