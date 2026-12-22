# Control 16 · Persistent practice

[Protocol](PROTOCOL.md) · [Evaluator](../../../scripts/bouncing/ready_score.py)
· [Ready rehearsal](../../../scripts/bouncing/bench_ready.py)
· [Windows records](windows/) · Linux [nominal](nominal.json), [load](load.json),
[mixed](mixed.json)

The next drop can use the motor fit saved on the previous drop. Its
benefit depends on the trial. In particular, keeping all completed
intervals hurt performance under mixed physics on both platforms.

## Repeated rendered releases

Each row covers the same 12 seeds as [Vision 12](../vision12/README.md).
Reopen the inverse from disk before each carried attempt. Start each
panel with a fresh prior. Keep PAN's normal live update rule within a
release. The evaluator supplies the camera turns and scores qualified
rises. Early counts cover the first 1.5 seconds. Height error is mean
absolute deviation from 160 mm across scored rises only. A single
early rise followed by failure can give a low height error.

| Platform and controller | Nominal | Load | Mixed | All | Early | Height error, mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Windows carry | 31 | 39 | 52 | 122 | 44 | 40.63 |
| Windows fresh PAN | 35 | 37 | 62 | 134 | 45 | 34.72 |
| Windows frozen PAN | 39 | 30 | 56 | 125 | 45 | 31.60 |
| Windows cold PAN | 20 | 15 | 21 | 56 | 44 | 53.89 |
| Windows CL694 | 4 | 4 | 4 | 12 | 12 | 20.23 |
| Linux carry | 46 | 35 | 52 | 133 | 45 | 36.80 |
| Linux fresh PAN | 42 | 22 | 62 | 126 | 46 | 32.44 |
| Linux frozen PAN | 35 | 22 | 66 | 123 | 46 | 35.07 |
| Linux cold PAN | 18 | 14 | 19 | 51 | 44 | 49.83 |
| Linux CL694 | 4 | 4 | 4 | 12 | 12 | 20.23 |

The first-drop rise sequences matched exactly in all six panels. On
Windows, carry gained on four later drops and lost on five. Differences
in seed order were 0, −1, +2, −5 / 0, −1, +1, +2 / 0, +1, −4, −7.
Removing the largest gain leaves −14. Linux gained on five and lost on
four with 0, −1, +2, +3 / 0, +2, +12, −1 / 0, +1, −8, −3. Removing
13903 changes +7 to −5. Early counts and height error worsened on both.
CL694 lacks turn recovery. Its result conflates vision and motor effects.
Windows reproduces the earlier PAN totals. The cross-platform variation
is unresolved. These runs reuse scenes and seeds, so report them separately.

## Operator path

The Sandbox test bus with one-exchange following and recorded simulated
marks completed six releases. Each session lost tracking on the first
drop and received a manual return on the second. All six returned to
the exact original target with torque enabled. Offline replay in each
pair checked 114 issued commands and 77 paired capture records. The
main checkpoint went from 3,575 to 5,060 updates, reopened in a new
controller and reached 8,635 then 10,120. Two fresh comparisons wrote
3,575 and 1,485 updates to separate files and preserved the main fit.
These counts cover overlapping motor intervals. The test exercises
persistence and reset logic. Recorded marks cannot respond to changes
in the policy. The closed-loop evidence is in the rendered table above.

On Windows the native window loaded CL694 and both real camera streams
at about 20 fps each with the serial port unopened. Neither blade nor ball
was detected in the dark scene. Live joint timing, the two-camera fit,
return accuracy under load and physical bounces are unverified.

## Reproduce

Use the Windows [practice environment](../vision09/README.md) or the
Linux project environment with EGL and single-threaded BLAS. Run
`python -m scripts.bouncing.ready_score` beside the Sandbox checkout.
Windows writes under `windows/`. For the virtual practice loop, run
`python -m scripts.bouncing.practice --demo-pan` and pass its printed
JSON path to `python -m scripts.bouncing.bench_ready`. The rehearsal
uses a temporary directory and leaves the actual learner untouched.
