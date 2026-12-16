# CL373 · One impact reveals two changes of racket angle

The public impulse direction identified the tool change on 60 of 64 native openings. The learned body map consistently selected joint index 4 by orientation relative to center motion. Across all seven conditions the same launch was unreadable each time. These are paired versions of 16 development shots. No changed action has been tested here.

| Roll, tilt (rad) | Read | Legal | Median error, two axes | Scalar | Zero |
|---|---:|---:|---:|---:|---:|
| 0, +.10 | 15 | 12 | .0255 | .1002 | .1000 |
| 0, −.10 | 15 | 10 | .0160 | .1002 | .1000 |
| +.075, −.075 | 15 | 11 | .0169 | .0752 | .1060 |
| −.075, +.075 | 15 | 11 | .0267 | .0753 | .1060 |
| 0, 0 | 15 | 13 | .0189 | .0034 | 0 |
| +.11, 0 | 15 | 8 | .0197 | .0062 | .1100 |
| −.11, 0 | 15 | 12 | .0238 | .0048 | .1100 |

Errors include missing estimates as zero action. The four new conditions pass the observation threshold. The second component has a persistent negative bias, including −.017 rad on the unmodified tool. Scalar estimation still wins on pure twist. All 64 new shots contacted, including 20 faults. Reused CL370 controls cost no new simulation. Capture and scoring took 269.29 process CPU seconds excluding spawned compilers.

Run `python -m scripts.continual.native_batch tool_frame_capture 0 1 2 3` then `python -m scripts.continual.tool_frame_score`. See [protocol](PROTOCOL.md) and [measurements](results.json.gz).
