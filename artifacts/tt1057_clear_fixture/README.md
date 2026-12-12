# One camera arrangement and one physically clear grip

TT1057 uses the 134° gripper camera and supports from [TT1056](../tt1056_diagonal_brace/README.md). It seats the blade 6 mm farther from the jaw using [TT1064](../../scripts/experimental/tt1064_clear_grasp.py). This changes the rigid paddle inertia and resolves a 3.42 mm overlap in the old fixed grasp. The same assembly and lens point in the same gripper-relative direction for both tasks. When enabled, the left lens also stays in the same world location.

| Input | Legal bounces | Valid estimates | Table returns, two historical starts |
|---|---:|---:|---:|
| Wrist only | 7 at cutoff | 149/150 | 1, 0 |
| Left and wrist | 7 at cutoff | 149/150 | 2, 1 |

Both bouncing trials ended at the 150-control limit. The two starts each stopped at two legal returns or an actual point end. This is a physical feasibility check on one historical drop and two historical starts. The players used a camera survey and their respective earlier task motors. [TT1059](../tt1059_shared_calibration/README.md) uses an orientation learned from table tennis for both tasks.

[Independent command replay](../tt1058_mount_audit/summary.json) verified all earned flights, both sets of table scores and positive clearance at 8,667 samples including terminal states. The smallest gripper assembly to blade gap was 2.498 mm. These checks cover simulation geometry and scoring only.

[Summary](summary.json) · [Raw trials](runs.json.gz) · [Runner](../../scripts/experimental/tt1057_clear_fixture.py) · [Audit](../../scripts/experimental/tt1058_mount_audit.py)
