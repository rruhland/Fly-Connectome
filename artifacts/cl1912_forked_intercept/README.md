# CL1912 · One preparation can cover both lateral replies

**A causal choice worked on practiced shots. Keep the current player.** A shared movement followed by a decision from the first inward ball estimate returned both opposite replies on starts 2 and 4 and the original on start 8. Reversing the choice earned zero. The same controller missed all six new targets and displaced six earlier wins. These are immediate replies on selected historical starts. No learning or streak improvement is claimed.

![The same initial base movement followed by strikes in front of and behind the base](options.svg)

[Protocol](PROTOCOL.md) · [Choice](CHOICE.md) · [Memory](RECALL.md) · [Transfer](TRANSFER.md) · [Scores](results.json) · [Checksums](files.sha256)

## What the player knew

On [CL1905](../cl1905_interior_contact/README.md), the arm had to begin moving before the incoming direction was visible. The question here was whether it could delay the **choice**. In practice only, the previous teacher fit two examples for each recovery, a forward reach on the original shot and a later reach behind the shoulder on the opposite response. Going behind the base reverses the relationship between pan and lateral travel. On 2/7 the blade met the ball at +260 mm and −222 mm laterally, while pan stayed positive at both hits. The plot uses measured pan and a calibrated estimate of blade center from those joints.

Keep the historical public recovery trigger and commands until four reads into recovery. [Retrieve](../../scripts/continual/forked_intercept_memory.py) by reference and visible outgoing position and velocity. At most 1.5 normalized distance to one of the three examples. Combine five joint rate streams until inward velocity exceeds .85 m/s toward the arm. Choose by the sign of visible lateral position plus half a second of visible lateral velocity. Use bounded joint reference feedback to join the selected movement. This sign rule followed inspection of the six public packets. The responsive player learns branch labels from those public examples. No simulator or target choice enters the [action callback](../../scripts/continual/forked_intercept.py). This test includes previously acquired motor demonstrations and the assisted tracker.

## Same observations, two choices

[Matched cuts](paired.json.gz) · [Responsive exchanges](responsive.json.gz) · [Height stress](stress.json.gz)

The primary equal mix earned four of six nominal legal returns in isolated native cuts. Always using the first movement earned three, always the second two, reversing the choice zero, delaying four reads three. A diagnostic 75/25 mix gave five, matching choosing between those two demonstrations with full advance knowledge. Select that weight after seeing the pilot. Re-observe each exchange from serve through immediate award or fault in the responsive simulator. The same commands covered 50, 40 and 46 reads before a branch. The first public differences were at offsets 46, 40 and 46. Starts are zero-based and follow-ups one-based.

| Start / follow-up | Responsive original / opposite | Continuous original / opposite | Rounded original / opposite |
|---|---|---|---|
| 2 / 7 | Win / win | 21 / 21 | 21 / 21 |
| 4 / 3 | Win / win | 21 / 20 | 18 / 21 |
| 8 / 3 | Win / miss | 21 / 0 | 21 / 0 |

Counts over 21 incoming heights spaced 0.1 mm from −1 to +1 before the bounce, fixed observations and movement through each stress. Every legal landing used the inner 50 mm of the blade. With the selected mix, four reads of delay cost both previously won opposite replies. Reversing the sign lost every hit. The opposite on 8/3 missed even with its rear movement chosen in advance. A separately fitted front strike landed at nominal but missed both perturbed heights. No common tested movement covered that pair reliably.

On equal windows across the six practiced shots, the full-information choice, equal mix and selected mix gave measured RMS speeds .917, 1.222 and 1.260 rad/s, rapid turns per second .986, 3.696 and 3.450 and jerk per speed 1,022, 1,192 and 1,182 per second squared. Issued jerk per speed 286, 2,286 and 2,291. Abruptly joining the practiced movement is costly.

## Where it fails

- Withhold that recovery history and the remaining bank returned one of six offers, including two abstentions. Removing the distance gate also gave one. On the other 28 CL1905 follow-ups, six responses changed and all six displaced wins. Overall on the 31 original shots, 22 → 19, including the three practiced saves.
- [Move each request 20 mm toward the middle](transfer.json.gz). Actual incoming bounces moved 32–304 mm horizontally. All six were legal incoming balls. Only one changed branch. Only one touched the paddle and none landed legally. Future tests should preserve the shared preparation while adjusting the meeting position and drive to the observed arrival. Require new incoming wins and retained historical wins.
- These are rehearsals on reused starts and deliberately altered target requests. The 21-height stress does not span the physical changes caused by small differences in requested position. No fresh games, live hardware, safety or production changes.

## Verification

The first alternate capture stopped on a comparison of raw events against JSON records. Replayed the CL1905 movement in full for the [alternate cuts](capture.json), comparing serialized events. The responsive file retains the original false `same` flags because the simulator stores [tuple-valued events](../../scripts/experimental/tt4_arena.py) and JSON loads lists. The [independent score](../../scripts/continual/forked_intercept_score.py) matches all 12 saved opponent contacts and incoming bounces field for field after serialization. It reissues all 1,336 commands on the practiced and changed responses and verifies every prior award and target displacement.

Use the checkout containing CL1905. Verify from the repository root. For regeneration retain only the four plans here in a separate checkout. Timings change hashes. About 308.01 CPU seconds including 29.61 on the first capture, chart and six tests, excluding brief inspections.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1912_forked_intercept/files.sha256
# Regeneration only
for part in capture native exchange stress transfer score chart
do
  taskset -c 2 .venv/bin/python -m "scripts.continual.forked_intercept_$part"
done
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_forked_intercept.py
```
