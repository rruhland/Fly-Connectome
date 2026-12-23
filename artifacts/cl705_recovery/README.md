# CL705 · Relaxing the requested position improves later contacts

[Protocol](PROTOCOL.md) · [Trial code](../../scripts/continual/recovery.cjs) · [Evidence](results.json)

**Keep simple proportional recovery for independent testing.** On 32 offers it gained 14 four-hit openings and lost two compared with holding the last target. It also beat asking the acquired table motor for a return to rest. This improvement is an execution choice. It supplies no evidence by itself for a learned recovery skill.

| Recovery | Pairs | Triples | Four | Five | Mean absolute normal y at fourth | Fourth reached | End pose close |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hold reference | 23 | 19 | 9 | 6 | 0.0349 | 29 | 0 |
| Proportional | 28 | 23 | 21 | 12 | 0.0103 | 30 | 29 |
| Table query | 27 | 13 | 4 | 0 | 0.0228 | 26 | 0 |
| Table query, inverse frozen | 27 | 16 | 11 | 3 | 0.0123 | 28 | 1 |
| Double, hold | 27 | 19 | 10 | 4 | 0.0575 | 22 | 0 |
| Double, proportional | 28 | 23 | 17 | 6 | 0.0121 | 22 | 19 |
| Double, table query | 28 | 14 | 2 | 0 | 0.0368 | 19 | 1 |
| Double, frozen query | 28 | 22 | 10 | 4 | 0.0223 | 22 | 1 |

Eight new seeds across four [CL703](../cl703_causal_impact/README.md) delayed bodies. Seven of eight releases drifted initially toward negative x. The primary rule gained eight four-hit starts on the normalized curves and four on the rate-limited family. After removing the strongest seed across all four bodies, nine net wins remained. Doubling the effort after a visibly new flight failed to improve consistently on both families. Reject the double-effort variant and the acquired equilibrium query. No tuning.

## What changed

After optical permission, the table motor can have a current request on one joint while its deadline has expired on another. For each idle component, the original policy retains the internal position reference. The new comparison reduces the remaining difference from the initial pose by one sixth each internal update. The existing movement limits and expiry still apply. There is no time sequence or contact flag. This acts on the **requested** joint position, independent of the measured angle. The learned timing and inverse still control the active requests. The table-query alternative used the same six-tick horizon for a zero-speed, resting-pose goal. Each controller received its own projections, issued commands and encoders.

The centering improvement concerns the face orientation, not how near the middle the ball landed. Absolute y tilt at contact four fell by 71%, while radial error across contacts two to four changed from 30.2 to 30.5 mm. Mean rise with simple recovery decayed from 161 through 133, 111 and 91 mm among contacts reached. The largest active opening was eight. The next priority is keeping the ball on the face while maintaining height.

## Ending near the start is only a proxy

Twenty-four of the 32 proportional runs went off the paddle. The arm finished near its initial position with small final change on 22 of those 24. Another four flights settled and all four ended near the initial pose. Three of four capped runs also met the pose test, giving 29/32 in total. Exclude those three from a post-termination result. The original hold method reached that condition in 0/26 off-face trials. No operator interaction, real readiness check, second offered drop or independent stop was tested here.

```sh
node scripts/continual/recovery.cjs | diff - artifacts/cl705_recovery/results.json
```

Full public V8 reconstruction and a cached donor gave identical results. Tests check unchanged active commands, held targets after expiry and matching outcomes when the issued commands were identical. Camera registration, projected hand cue, supplied ready pose and simplified physics remain. No device access. Native execution and Node I/O remain unverified.
