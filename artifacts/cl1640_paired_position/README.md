# CL1640 · Both cameras saw the ball but the velocity was missing

[Protocol](PROTOCOL.md) · [Pairing](../../scripts/continual/paired_position.py) · [Motor](../../scripts/continual/paired_position.cjs) · [Verification](../../scripts/continual/paired_position_score.py) · [Results](results.json) · [Tests](../../tests/test_paired_position.py)

**All 32 original powered hits were retained while removing 16 abrupt stops on these older offers. The subsequent [interruption test](../cl1642_flicker_play/README.md) broke that apparent guarantee three times. Do not adopt.**

The [CL1613](../cl1613_camera_brake/README.md) brake limits the next pitch increment to four counts when the age of the last accepted sample exceeds 86⅔ ms. Another missed exchange would expire the 120 ms window. On 157011 and 154612 a single missing side center also suppressed the *next* velocity. A new center was available then but the previous frame needed to estimate speed was missing.

In this simulation compare the unchanged brake against using the original CL1530 bounded action when the last side frame in this read contains the ball and face, with a wrist ball within 52 ms and both images ≤68 ms old. This does not create a new velocity sample, extend expiry or grant movement. It removes the extra precaution for a single observed position pair, which can still precede an abrupt stop. The two exceptions were known before testing.

| Panel | Original hits / abrupt stops | Capped | Paired | Peak travel ° original / paired | Measured rapid turns original / paired |
|---|---:|---:|---:|---:|---:|
| Mixed, 24 drops | 23 / 10 | 22 / 0 | 23 / 0 | 2.844 / 2.341 | 14 / 15 |
| Inward, 16 drops | 9 / 6 | 9 / 0 | 9 / 0 | 2.680 / 2.355 | 9 / 10 |

The paired rule altered the first command relative to the cap on read 8 in each affected session, restoring a win at 157011. The other change, 154612, did not change its score. Every drop's powered score equaled the original. All eight held controls remained still. Paired median post-stop travel on the two panels was .682° and .475°. Abrupt means a last step larger than four counts followed by a mandatory hold. This measure leaves other aspects of movement quality open.

Regenerate the two affected groups with active cameras, then replay all groups with the rule applied to saved deliveries. On each of six remaining groups it never changed a capped decision, so the paired arm had identical inputs and commands throughout. Rebuild the bounded actions, encoder learning, contact histories and exposure clocks. [CL1641](../cl1641_velocity_return/README.md) checks a separate population of existing camera receipts. No live equipment or operational permission was changed.

With earlier artifacts available and new outputs absent, run `python -m scripts.continual.paired_position PANEL` for mixed and inward in the CL1616 environment. For each, run `python -m scripts.continual.paired_position_score G PANEL` with G from 0 through 3 and finally the scorer with no arguments. Recorded CPU 139.91 s.
