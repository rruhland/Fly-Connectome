# CL1621 · The hand moved through the original grip windows

[Protocol](PROTOCOL.md) · [Detector](../../scripts/continual/grip_evidence.py) · [Active scenes](../../scripts/continual/grip_evidence_play.py) · [Pixel checks](../../scripts/continual/grip_evidence_score.py) · [Registered patches](results.json.gz) · [Summary](summary.json) · [Additional negatives](TRANSFER.md) · [Transfer script](../../scripts/continual/grip_evidence_transfer.py) · [Results](transfer.json) · [Tests](../../tests/test_grip_evidence.py)

**Lowering the grip windows caught four of eight false Ready cues, then none of 26 in different scenes.** Keep the separate research veto. This observation check never issued a command. It indicates where the apparent separation came from and why it cannot authorize a release.

![Four simulated descents with the ball still in the hand](evidence.svg)

[Full image](evidence.svg) · [Generate the comparison](../../scripts/continual/grip_evidence_view.py)

## Why the original detector missed it

On [CL1620](../cl1620_ready_texture/README.md) the pinned finger comparison reported separation for all eight held descents. Neither its texture nor outline estimator returned usable motion. All 24 original grayscale templates had sufficient contrast. The best moving correlation exceeded .78 in 15 cases, but never beat the stationary alternative in any of the 24. The required margin was .045. Even after removing the fingers entirely, the original strips reported separation in six of eight held examples. Stationary background detail can win this comparison.

In the 73 × 89 pixel registered patch, the resting ball center is at (36,56). The original lateral windows end at row 52. Straight, uniform fingers moving down can leave almost the same image there. To measure their contribution, rerender the two exposures without fingers and subtract that image from the original at each instant. Average the absolute change in that difference over each pair of strips. On held descents the median was .82 gray levels on the original sides and 14.15 one radius lower. The corresponding effect of removing the ball in the lower windows was .32 levels. The graphic shows the locked clock and the same held reference twice for comparison.

Adding three contrasting circles of radius 4.5 mm on each rendered finger caused the existing grip motion check to object on five of eight held cases and zero of sixteen drops. This diagnostic retains the original marks and compares only grip evidence. The simulator's smooth fingers contribute to the problem. Actual hand appearance, shadows, motion blur and occlusion could differ substantially.

## What the extra comparison did

Keep the pinned check. Compare two more equal side strips shifted down 16 pixels, with identical thresholds. Object only to a current cue when a moving template is strongly preferred. Never add or retime a cue. On 142018 and 142036 both clocks produced a new objection. Removing the fingers erased every objection and removing the ball retained every objection. On 142009 the displacement exceeded the remaining search area. On 142027 the lower windows still matched the stationary image better. All 16 genuine drop cues remained, including two where the research motor stayed inactive. Original outcomes included 14 starts and 12 consecutive powered hits from contact two. Every one of the 1,800 original command vectors, the full records and both original pixel frames per cue reproduced exactly.

On the first four [CL1624 rooms](../cl1624_swept_support/PROTOCOL.md), the unchanged comparison retained all eight timely and 26 false or early Ready cues. Two offers were silent. Thirty grip comparisons were available, three lacking room to test the expected motion. Four early cues came before delayed releases. Combining each observed cue with the independent research indication at the later time produced five timely, two late, zero false and 29 silent cases, identical with or without the added comparison. This retrospective intersection includes stale earlier cues and is unsuitable as an operating rule. These 36 development cases include only four independent held prefixes.

## Reproduce

Use the CL1620 environment and pinned public Git object. Run the score and plot to check stored evidence, then the two rendering commands to regenerate. The renderers check existing records without overwriting them. CL1621 compares the first cue only. It does not reproduce physical trials or report an independent play improvement.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B -m scripts.continual.grip_evidence_score
.venv/bin/python -B -m scripts.continual.grip_evidence_view
.venv/bin/python -B -m scripts.continual.grip_evidence_play
.venv/bin/python -B -m scripts.continual.grip_evidence_transfer
.venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_grip_evidence.py tests/test_ready_gate.py tests/test_ready_texture.py
```

Paired generation used 134.10 CPU seconds. Additional scenes used 67.68 seconds. Initial instrumentation attempts found the image rotation between the simulator and the observer. The final comparison includes it and checks pixel hashes before scoring. Thirteen tests passed.
