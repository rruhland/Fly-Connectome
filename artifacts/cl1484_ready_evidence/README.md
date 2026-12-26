# CL1484 · Did the side camera actually lose the ball?

[Locked comparison](PROTOCOL.md) · [Public observations](../../scripts/continual/ready_evidence.py) · [Replay](../../scripts/continual/ready_evidence_score.py) · [Scores and pins](results.json) · [Ready review](../../scripts/continual/ready_evidence_review.py) · [Review protocol](REVIEW.md) · [Examples and pins](review.json)

**Keep the existing protections.** On [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65), six of seven first unsupported reads still had a ball and face mark. Five showed the ball below the face center. A schedule that transfers each rejected mark at a fixed elapsed read can penalize a simulated ball that is still bouncing over the paddle. Estimating the image level from the current flight added no powered wins over a simple zero reference. A visible mark cannot establish identity, playability or valid continuation.

## What the recorded arm and cameras showed

Eight activations, 205 completed reads, 204 active table samples including eight batches of two. Of 25 samples without a reconstructed position, 21 had both coordinates and 20 were below the moving face. Four lacked a ball mark. Six other frames lacked the face but retained reconstructed positions. No completed read lacked a frame younger than 70 ms. No first loss had an accompanying wrist mark on its row or a later supported read. The extracts cannot verify a separate fresh wrist fallback.

Times are from activation. Gap is upward from the changing face in held radii. The final column shows peak absolute encoder displacement from the first unsupported reading in degrees for shoulder, elbow and wrist flex, over the next three readings or until the log ends.

| Attempt | First unsupported ms | Gap | First low | Encoder displacement |
|---|---:|---:|---:|---|
| 51 | 834 | −.617 | 2.379 | .09 / .17 / 0 |
| 52 | 667 | −3.763 | 2.105 | 0 / 0 / 0 |
| 53 | 867 | −3.357 | 2.361 | .35 / .09 / .08 |
| 54 | 767 | −1.386 | 2.962 | .09 / 0 / 0 |
| 55 | — | — | 2.397 | No loss before timing failure |
| 56 | 866 | −2.270 | 2.636 | .09 / 0 / 0 |
| 57 | 666 | No ball | 2.672 | .09 / .18 / .18 |
| 58 | 699 | +.322 | 2.386 | .18 / 0 / .09 over one interval |

Pitch targets stayed unchanged from the preceding read in all seven windows. **Six showed further encoder movement.** This includes the 33 ms available before the discontinuity on 58. The other windows cover 99–101 ms. The rounded coordinates cannot establish paddle stillness, actual contact, the cause of rejection or a mechanical response to a particular write. In the two annotated clips 51 and 52 these losses are well after their observed second lows.

## How much does the interpretation matter?

Keep [CL1458](../cl1458_support_hold/README.md)'s delayed-motion hold scores, native support and all eight completed-read caps. The timed stress additionally holds on the first unsupported Desk read. For a visible downward crossing at rejection, instead impose that image condition at its first occurrence on each simulated path. Keep all actual missing-ball and stale-frame interruptions. Fixed uses gap below zero. Adaptive subtracts 1.3 radii from the first visible low and uses that level. Raw retains only the completed-read, missing-ball, stale-frame and native constraints. All these are sensitivity tests. No changed history is fed back between attempts.

Each cell gives consecutive powered hits from the second contact / runs reaching three. Each row crosses 32 simulated releases with eight repeated histories. Both panels reuse seeds and both learners use the same practiced motor. Online and frozen differ in arm updates.

| Surface and arm | Timed | Fixed | Adaptive | Raw |
|---|---:|---:|---:|---:|
| Original online | 187 / 3 | 189 / 5 | 189 / 5 | 189 / 5 |
| Original frozen | 152 / 0 | 152 / 0 | 152 / 0 | 152 / 0 |
| Livelier online | 286 / 17 | 300 / 31 | 300 / 31 | 300 / 31 |
| Livelier frozen | 262 / 19 | 278 / 31 | 277 / 30 | 277 / 30 |

Under adaptive stress, updating versus frozen gained 45 and displaced eight original hits, gained 41 and displaced 18 livelier hits. First offers matched at 24 and 52. Livelier online retained 101 pairs and zero fours, frozen 84 and three. Online gained 14 livelier hits versus timed without displacement. Frozen gained 16 but lost one on 142030 crossed with 58. Retaining 23 instead of 21 actions lost a triple. These are paired sensitivities across repeated starts, with no new control or physical performance claim.

**Why the apparent gain is misleading.** First-low calibration flagged six actual first losses versus five with zero. It also flagged earlier on all eight records, including 55 with no subsequent rejection in the completed data. The first visible low was a median 2.39 radii on Desk versus 1.71 original and 1.77 livelier when found. On 128 active simulated traces there were 118 observed lows, three adaptive alerts and zero fixed alerts. No alert preceded a further contact or displaced a native score. All 16 waits stayed inactive. The adaptive comparison passes the narrow diagnostic screen with very little exposure and matches the optimistic raw comparator on **every score**. Its apparent advantage comes from dropping a timing constraint. It supplies no evidence that calibration improves movement.

Next render the visible ball continuing past the edge through loss of reconstruction. The [base simulator](../../scripts/continual/flexible_desk.py) removes the ball when the episode ends. Preserve genuine blind intervals separately and compare estimates during actual short rebounds and settling before considering any control use.

## Reproduce or review numeric Ready files offline

From repository root with the pinned public Git object available, use the following commands. A run without `--verify` creates the scores only if absent.

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.continual.ready_evidence_score --verify
.venv/bin/python -m scripts.continual.ready_evidence_review | cmp - artifacts/cl1484_ready_evidence/review.json
.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_ready_evidence*.py
.venv/bin/python -m scripts.continual.ready_evidence_review artifacts/cl1300_ready_feedback/example/drop-0.json
```

Pass one or more non-demo numeric Ready v3 file paths to the last command. Each file is independent. With five consecutive ball and face pairs before activation the reader estimates scale from the median apparent radius. Missing point fields in both synthetic CL1300 examples correctly suppress the loss classification. A recorded null point is an explicit rejection. Unknown issued targets or missing encoders limit the motion review. Output is relative and remains on stdout. No private files, device access, checkpoint writes or permissions are needed.

Generation .93 CPU s, verified replay .78 s, review .11 s and 11 focused tests passed in 1.08 CPU s. These timings exclude exploratory inspection and initial debugging. Standard library replay. [Evidence tests](../../tests/test_ready_evidence.py) · [Reader tests](../../tests/test_ready_evidence_review.py).
