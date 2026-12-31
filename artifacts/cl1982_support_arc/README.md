# CL1982 · Watching the lower half of the ball

[Plan](PROTOCOL.md) · [Frozen test](LOCK.md) · [Inputs](lock.sha256) · [Scores](summary.json) · [Reproduction](reproduce.sh)

**A visible release became easier to recognize. Keeping the ball over the paddle is still a barrier.** Checking the lower arcs in both images gave 62 timely starts versus 34 strict. With the same learned motor it reached two powered returns on 11 of 72 simulated offers, versus zero strict and four with the earlier cross check. It also accepted a moving grasp and 63 of 72 unresolved suspensions. No automatic release authority or real performance claim.

## After activation

[Simulation](../../scripts/continual/support_arc_challenge.py) with all waits and misses. The CL1958 public session uses the fixed CL1956 broad motor in every run. The only change is the engagement observation. There is no online weight update. A powered run starts at contact two. Each consecutive contact needs local upward face speed above 50 mm/s and the indicated rise during active play. No initial contacts qualified and no run reached three. Lead is median time to first contact among starts.

| Observation | Timely / late / wait | Lead, ms | One / two at 45 mm | One / two at 50 mm |
|---|---:|---:|---:|---:|
| Strict | 34 / 3 / 35 | 18 | 16 / 0 | 16 / 0 |
| Earlier cross | 22 / 0 / 50 | 57 | 15 / 4 | 12 / 4 |
| Both arcs | 62 / 0 / 10 | 50 | 36 / 11 | 30 / 11 |
| Check the streak late | 18 / 3 / 51 | 18 | 8 / 2 | 8 / 2 |
| Follow the earlier arc | 29 / 30 / 13 | 0 | 24 / 8 | 24 / 5 |
| Additional withdrawal check, post hoc | 62 / 0 / 10 | 50 | 35 / 11 | 30 / 11 |

Arc gained 21 openings at 45 mm and displaced one versus strict. No pair losses against either reference. Eleven pairs came from three settings, six, four and one. Removing the best setting leaves five gains versus strict and three versus cross. Ten pairs occurred in the stronger contact settings. Only twelve arc starts left 67 ms to first contact.

**More movement overall.** Measured rapid reversals rose from 3.00/s strict to 5.42/s arc, and mean blade travel during 500 ms after expiry rose from 6.77 to 12.24 mm. On 23 offers within 10% measured speed, jerk per speed went from 576 to 564 s⁻² and reversals from 5.96 to 5.85/s. On 25 offers matched on command speed, issued jerk per speed went from 675 to 656 and reversals from 6.38 to 6.46/s. The prespecified comparison passed timing, pair and visible-control checks but failed on overall reversals.

## A matched tilt change removed every powered pair

In a [separate comparison](TILT.md) of 24 balanced releases with arc, change only the simulated paddle tilt from the nominal draw to +4° or +5.2°. The same 19 offers started on exactly the same reads. Powered pairs fell from five to zero at 45 mm and from four to zero at 50 mm. Third physical contacts fell from 22 to seven. Signed image shift between the first two near-paddle lows went from a median −.77 to +2.61 held radii, increasing in all 15 comparable cases. Both median intervals were 241 ms. Public Desk 65 had +2.41 radii and 224 ms. This is one plausible contributor to the observed motion. Camera angle, release and contact mechanics can affect the same marker.

## What the cameras saw

The [observer](../../scripts/continual/support_arc.py) measures foreground beside and beneath a moving ball after accounting for its color mixed with the empty background. Arc recognized 22 ordinary, 18 oblique and 22 vertical releases. Cross, which looks for sideways withdrawal, saw 20, two and zero. Each gave one false cue among 192 visible holds. A [later withdrawal check](RETREAT.md) requiring at least half of nearby foreground to disappear in both views removed the observed arc error. It delayed four starts and cost one 45 mm opening. This was a development adjustment.

For 47 of the 63 hidden false arc cues, the entire decoded image and mark history was identical to the paired genuine fall through the cue. Across all 72 unresolved suspensions the first observable difference never left 67 ms to first contact. [Negative controls, timing and optical limitations](REPLAY.md).

## Transfer and replay

[Optical evidence and replay API](REPLAY.md) · [Hand entry](ENTRY.md) · [Paired frame loss](LOSS.md) · [Historical images](HISTORY.md) · [Size stress](RADIUS.md). The native Ready buffers can supply these observations offline, without a new camera setting. The normalized public records lack the required pixels. The offline reader agreed with direct simulated delivery on 468 of 468 snapshots.

When the hand first entered and brought the ball into place, arc had 18 timely observations on 24 releases and no premature cue. Keeping every exposure recovered five of the six misses. On CL816, arc gained 22 timely observations on 32 genuine releases over cross, with 15 false on 72 changed controls. The older camera data expose a separate weakness. Seven of eight public Desk 65 approaches exceeded 1.45 times held radius. None of 69 measurable synthetic approaches did. Under the added size stress, cross accepted 19 of 24 supporting fingertips, arc none. The stress reused the same decoded passive images.

## Reproduction and limitations

Only simulation and pinned public data. Each of twelve settings pairs cameras with one body, hand and contact response. Three hand presentations at each of two heights yield 72 offers on 24 underlying releases. The base contact in eight settings comes from the slow Desk model. Four add .12 to the coefficient. Three change the level pose, six add positive tilt and six have packet loss. Held radii span 19–28 pixels under 20–29 ms exposures. All use complete synthetic 640 × 480 raw JPEG frames and the R8 detectors. Hand geometry is an approximation using moving capsules and a stationary background. There is no complete palm, skin lighting model or contact between fingers and robot. A hand cannot brake or redirect the blade here.

Run [reproduce.sh](reproduce.sh) from a separate checkout with this study's generated JSON and compressed outputs absent. All 63 tests passed. The recorded CPU total is 1,861.70 seconds. The evidence includes execution times, so checks compare outcomes separately from timing. Source locks and stored output digests can be checked with `sha256sum -c artifacts/cl1982_support_arc/files.sha256` in the original checkout. CPU totals in [summary.json](summary.json) cover saved simulation, supplementary checks and reporting, excluding interpreter startup, native builds, exploration and tests. No changes to historical code, physical settings, launcher, standard controller or approved operating conditions.
