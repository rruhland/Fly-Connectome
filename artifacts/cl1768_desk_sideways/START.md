# Which side did the next return favor?

This reader examines existing non-demo Ready v3 JSON drops from a fixed table camera. It runs locally using Python 3.10 or newer. It reads numeric records, prints results and has no device or network access. Keep recordings private. It does not control the arm or establish whether a movement would work.

Unzip the kit. In that folder try the supplied simulated examples. On Windows use `py -3` in place of `python3` if needed.

```sh
python3 -I -B desk_sideways_ready.py simulated.json
python3 -I -B desk_sideways_ready.py missing.json
```

## Inspect one setup

Use an existing file or a directory of saved drops from one setup. The usual folder is `runs/ready/drops` under the Ready working directory. For a directory the reader examines only top-level JSON files in name order. Each forecast starts from scratch. No video, local learning state, absolute time or paths appear in the report.

```sh
python3 -I -B desk_sideways_ready.py "/path/to/drop.json"
python3 -I -B desk_sideways_ready.py "/path/to/runs/ready/drops" --json
```

1. **Check coverage.** A missing steady scale means the reader could not match five consecutive stable views of a held ball above the resting blade before activation. It also needs a ball and face at activation. Later marks need a plausible radius and a reconstructed position when logged. The live player's retention state is unavailable. Skipped files, absent activation, missing marks or an unconfirmed second low give no evidence about side. A zero denominator means no comparison.
2. **Read the second low first.** Positive is image right of the moving face, in held ball radii. Drift is the change between the two lows. A ball can drift right and finish left. Lows are local minima of the vertical gap below 3.8 radii with a subsequent higher mark. They can be distorted by occlusion, tracking or screen orientation.
3. **Compare the earlier views.** Grant holds the initial position. Rise projects the first rising displacement over 250 ms from the first low. Two adds another mark. Decline waits until the gap decreases. These last two estimate flight duration with gravity and 20 mm per radius. They all use the same moving blade reference. Two events may share a read.
4. **Read uncertainty.** The first ± column allows each measured horizontal offset to vary independently by 0.10 radius. The second also allows horizontal mixing of vertical gap up to the tangent of 8°. Both keep heights, scale, timestamps and detection choices fixed. A range crossing center is marked uncertain. Even a stable sign can be wrong. These are sensitivity checks, with no guarantee on camera error.
5. **Read lead in milliseconds.** Each value subtracts the receipt time and an assumed 10, 40 or 70 ms of image age from the second low's stamp. Negative means the apparent event may already have happened. A missing second low leaves all leads unknown. The summary counts matching sides with at least 100 ms under the middle assumption, then restricts to comparisons where both signs survive the wider range. This is a comparison point only. It excludes time to choose and move, and cannot verify physical contact.

For a setup, check both observed sides and the number of missing returns. Agreement on one-sided drops can arise from guessing the usual side. The reader cannot infer a physical steering direction, determine camera alignment or recommend any motor adjustment. Tested on simulated files only. Errors in format, unsupported records, direct symbolic links and files over 32 MB are skipped with exit code 1. Exit status reflects file processing only.
