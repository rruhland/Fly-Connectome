# CL695 · Time available to change the second stroke

[Protocol](PROTOCOL.md) · [Audit and checks](../../scripts/continual/desk_timing.cjs) · [Results](results.json) · [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) · [Active objective](../../docs/reconstruction/PLUG_AND_PLAY.md)

**Keep both early recovery and descent-only control in the next comparison.** The second low in recording 51 leaves little time after observed descent. Recording 52 allows more time. The evidence does not establish which strategy would win. These two clips are known failures, with no release denominator or independent contact sensor.

## Read time changes the decision

Use the normalized table camera gap between the ball and the moving face in units of the held ball radius. An optimistic diagnostic takes a witnessed approach, an increase exceeding 0.35 radii near the face, then a decrease exceeding 0.16. Process samples in exposure order, credit them only on the read that consumed them, and require consecutive visible positions. Multiple frames from one read provide no intervening opportunity to move. The second low is the frame identified by human review, used for evaluation only.

| Attempt | First rise read (ms) | Descent read (ms) | Second low frame (ms) | Margin at rise (ms) | Margin at descent (ms) |
|---|---:|---:|---:|---:|---:|
| 51 | 166.86 | 266.69 | 303.11 | 136.25 | 36.42 |
| 52 | 166.64 | 300.12 | 389.11 | 222.47 | 88.99 |

The median measured delay to sustained motion on the **initial** material request was 67 ms for the elbow, 133 ms for wrist flex and 200 ms for the shoulder. Seven of eight shoulder responses resolved. One of two nominal descent margins was below the elbow reference. The preregistered criterion for prioritizing early recovery alone failed. Taking any signed change gives 69.68 and 88.99 ms. Requiring 0.5 radii gives 36.42 and 55.60 ms. Allowing 40 ms additional age on the low frame leaves −3.58 and 48.99 ms at nominal descent. Reversing an already loaded arm may differ considerably from starting it. A trial should model the transition explicitly.

## Separate position and size evidence

Seven of eight R8 activations had at least one radius over 1.45 times the reference by 150 ms. Attempts 51, 52 and 54 each had an early pair with identical enlarged radius to reported precision and changing relative center. In the [detector](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/ready_views.py#L203-L237) a new center can come with an old radius. The extracts cannot identify whether that path ran. The first rejected frame alone can erase history. Deduplicating the second sample cannot address that.

This diagnostic deliberately lets a reported position contribute through size changes. It omits wrist motion, absolute image motion, size and edge gates. It cannot reproduce the full R8 observer, distinguish every distractor, verify an impact, or certify a safe trigger. No commands were issued. In closed loop timestamp center and size separately. Compare a learned reliability estimate with strict R8, a relaxed threshold, ignoring reused sizes and shuffling source information. Count all offered releases, non-drops and wait time. Preserve holds on ambiguous identity. Require better second and third active hits with settled reset and no increase in carried-ball activations.

## Reproduction

Fetch the pinned source into the object database without switching branches and run the offline audit from the repository root.

```sh
git fetch origin real-bouncing
node scripts/continual/desk_timing.cjs | diff - artifacts/cl695_desk_timing/results.json
```

The GitHub connector supplied the two public CSVs. The analysis and embedded checks ran in V8 with those strings supplied to `main`. The Node file-loading wrapper and native simulator have yet to run because the cloud machine failed to start. No private records or hardware were accessed. Primary analysis with an independent sensor review by desk_inference.
