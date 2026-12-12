# Does more demonstration experience fix late control?

**An eightfold increase in demonstrations reduced reference error by 10.8% and barely changed predicted returns.** The mean nominal return rate stayed between 89.2% and 90.0%. Do not invest in scaling this imitation readout alone.

| Training strokes | Predicted returns by curriculum, out of 250 | Mean rate | Mean reference RMSE, rad | Mean clipped cost ↓ |
|---|---|---:|---:|---:|
| 120 | 225, 226, 218 | 89.2% | 0.0861 | −1.30 |
| 240 | 224, 228, 223 | 90.0% | 0.0823 | −1.47 |
| 480 | 224, 227, 223 | 89.9% | 0.0799 | −1.50 |
| 960 | 224 shared | 89.6% | 0.0768 | −1.57 |

Each of three permutations of the same eight source games supplies nested training sets. The full set is shared. Only the number of prior strokes changes. The ten fits agree on success for 181 cases, disagree on 65 and fail together on four. Picking a winner after observing the result would give 246/250. This is a retrospective upper bound on the same 250 cases. There are only four held games, with 190 cases from a single game. These are teacher-prepared trajectories with a shared teacher suffix after the ten predicted reference targets, as in [TT640](../tt640_sensitive_motion/README.md). No direct player gets that future suffix.

## Reusing the fast grader

Use `grade_environment()` with `tt639_archive_model.load_state` for training-only nominal scoring. The reduced program constructs an isolated body and scorer without loading the teacher's memory, search, renderer or opponent game. The first attempt omitted the live worker's starting-posture context. Reference costs differed, so the harness aborted before saving any learning curve. Restoring the original posture during resets reproduced all 500 earlier teacher and ordinary legality labels and their costs to within 1e−9. The 2,750 nominal scores took 57.6 CPU seconds including 1.45 seconds of grader construction across four workers. Process imports and validation of inputs are excluded.

[Protocol](protocol.json) · [Learning curves](summary.json) · [Source](../../scripts/experimental/tt641_experience.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt641_experience "$i" & done
wait
python -m scripts.experimental.tt641_report
```
