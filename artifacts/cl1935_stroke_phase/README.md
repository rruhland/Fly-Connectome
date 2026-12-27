# CL1935 · Timing an ordinary strike after a new optical reading

**Keep the existing movement.** On 113 unfamiliar CL914 follow-ups, the fitted timing rule changed two actions and earned 89 returns, the same as ordinary play. Two signed alternatives changed many more strokes. Both found the same robust rescue and displaced a different win. No shift touched a previously missed ball on either archive. This was a matched development study. No new games, streaks or qualification.

[Protocol](PROTOCOL.md) · [Policy](../../scripts/continual/stroke_phase.py) · [Native grading](../../scripts/continual/stroke_phase_native.py) · [Checks](../../scripts/continual/stroke_phase_score.py) · [Scores](results.json) · [Post hoc geometry](diagnosis.json) · [Hashes](files.sha256)

## Design and checks

Practice on all 159 [CL909](panel_909.json.gz) carry follow-ups and evaluate on all 113 [CL914](panel_914.json.gz) carry follow-ups. The 24 start IDs per archive are disjoint from each other and the earlier CL908 training set. Both archives contain old assisted simulations previously used in development, including the CL1930 gate check. No CL1790 series entered fitting or scoring. The prespecified stop applied after CL914. No CL1102 replication or active replay.

Reconstruct the ordinary CL908 proposal including any fourth-read revision. After two apparent rising packets, wait for a velocity change inconsistent with simple propagation, following [CL1837](../cl1837_after_bounce/README.md). This can be a false rise. Require at least eight elapsed intervals and six remaining to both the revised forecast and the planned drive. At that read, compare the current and prior flight predictions along the expected face normal. Express a delay in 60 Hz ticks. Estimate progress from actual joint positions versus an eight-tap response model fitted to CL909. Add .35 times this progress and subtract a kernel-weighted timing bias from successful CL909 strokes for the centered rule. The raw rule uses the optical delay alone.

The primary rule fits Gaussian kernel ridge regression on public motion, optics and progress to predict the change in legal award for six shifts. The target combines 60% nominal and 40% mean across three heights. Subtract .025 per tick of shift and require predicted gain above .045. The no-encoder control zeros progress in the fitted query, and the wrong-association control rotates training contrasts by 19. Opposite reverses the learned action. Signed and centered rules round to the nearest available shift. Positive delays the movement. Shift the integrated joint command path by a cubic ramp and difference it back into bounded rates. No per-shot optimization, future camera evidence, hidden body state or simulator search in the controller.

The native cut at each cue is for grading. Verify the original actions through recovery or the end of the proposal, measured joints up to contact, physical prefix through the decision, original contact and legal award. Reissue each action with an independent engine check. The unchanged and altered movements are held fixed at nominal and ±1 mm incoming height from the cue. Stable means all three legal. The shifted heights are correlated mechanical stresses with unchanged observations. They cannot measure feedback after a disturbed observation. The scorer rebuilds actions, including queries from prefixes truncated at the decision.

## Direct results

Practice had 129 eligible shots including 23 of 24 misses. Even selecting with hindsight, none of the six shifts rescued a nominal miss. This left no positive nominal rescue examples for the learner. CL914 had 86 eligible including all 24 failures. The median planned time remaining was 13.19 ticks. There were 2,799 and 1,887 native action and height checks respectively.

| CL914 action | Changed | Touched | Legal | Gained / lost | Stable | Measured rapid turns | Measured jerk per speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 0 | 100 | 89 | 0 / 0 | 84 | 82 | 581 |
| Learned | 2 | 100 | 89 | 0 / 0 | 84 | 81 | 581 |
| Opposite | 2 | 100 | 89 | 0 / 0 | 84 | 82 | 581 |
| No encoder | 5 | 100 | 89 | 0 / 0 | 84 | 81 | 581 |
| Wrong associations | 2 | 100 | 89 | 0 / 0 | 84 | 80 | 581 |
| Raw | 69 | 100 | 89 | 1 / 1 | 85 | 105 | 585 |
| Centered | 76 | 100 | 89 | 1 / 1 | 84 | 114 | 586 |
| −.25 / +.25 | 86 | 100 / 100 | 88 / 89 | 0 / 1 and 0 / 0 | 85 / 84 | 99 / 73 | 578 / 569 |
| −.75 / +.75 | 86 | 100 / 100 | 89 / 89 | 1 / 1 and 1 / 1 | 86 / 80 | 108 / 68 | 597 / 563 |
| −1.5 / +1.5 | 86 | 97 / 100 | 89 / 88 | 1 / 1 and 2 / 3 | 84 / 77 | 137 / 59 | 648 / 546 |

Selecting in hindsight would rescue three, only one stable. The raw and centered decisions both advanced start 21 leg 8 by .75 tick. Forward exit speed rose from .95 to 3.72 m/s. The original already won both perturbed heights. The same advance lost start 7 leg 4, reducing forward speed from 3.31 to 2.95 m/s. On 58 changed raw cases with paired exits the median velocity change was .246 m/s. On the 13 no-contact failures, even the closest of six altered approaches or the original reduced center distance by a median of only 2.71 mm.

All motion uses the shortest shared window from each cue capped at 46 reads. Rapid counts a second reversal within three reads with adjacent step magnitudes above .001, across five joints. No rapid issued reversals. Measured RMS rad/s was 1.270 ordinary, 1.269 learned, 1.271 raw and 1.270 centered. Jerk per speed in s⁻². Median / p95 / max thread time for eligible queries was 1.25 / 3.50 / 6.07 ms, including history scan, controls and construction of the learned action. This excludes inherited tracking, initial proposal and physics.

## Where did the paddle go?

After scoring, [compare](../../scripts/continual/stroke_phase_diagnosis.py) the clipped public in-plane offset already fed to the learner against the actual offset at contact or closest approach. Its magnitude ranked no-contact versus contact at AUROC .985 practice and .956 challenge. Direction cosine on the 11 and 13 complete eligible misses was at least .988 and .925 respectively, rounded. Public information about the direction is present.

Match the same 13 CL914 misses against the earlier CL1837 fresh spatial correction with identical baseline commands and approach. Eleven changed. Median blade-center displacement was 42.57 mm, yet the median signed projection along the requested gap was only .79 mm. One new contact, zero awards. The six moves over 40 mm all concerned downward targets with shoulder and elbow each within .052 rad of its lower bound at ordinary closest approach. All six moved the blade upward between the two approaches. The approaches can occur at different times, so this is a description of outcomes. It does not prove that the joints made the requested placement impossible. Test a different preparation before the joint limits bind.

## Reproduction

Revision `3fe8a10cd` plus this addition. From the repository root verify retained outputs first. Regenerate only in a separate checkout without the generated CL1935 records. Timing varies. No live, sealed, hardware or player changes.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1935_stroke_phase/files.sha256
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_stroke_phase.py

# Regeneration
taskset -c 2 .venv/bin/python -m scripts.continual.stroke_phase_native
taskset -c 2 .venv/bin/python -m scripts.continual.stroke_phase_score
taskset -c 2 .venv/bin/python -m scripts.continual.stroke_phase_diagnosis
```

13 tests passed. CPU seconds from shell timing include 173.675 native, 7.743 scoring, 1.032 diagnosis and 2.950 tests, 185.40 total. Excludes brief inspections and checksum verification. Usage unknown.
