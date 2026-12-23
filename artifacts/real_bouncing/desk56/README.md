# Desk 56 · Paddle motion when the hand keeps the ball

**Offline only. Keep the stronger opening out of live Ready.** We
continued the [Desk 53](../desk53/README.md) hand challenge through
the simulated motor bus. The [Desk 55](../desk55/README.md) wrist
projection sometimes increased movement on false releases. Checking
the motion of nearby contours removed most false starts but missed
the one with the largest simulated blade displacement.

[Panel manifest](panels.csv) · [Scores](scores.csv) ·
[Motion types](cases.csv) · [False starts](starts.csv)

| 288 carried motions | Started | Center moved | At least 20 mm | Largest displacement | Starts avoided / introduced vs Ready |
|---|---:|---:|---:|---:|---:|
| Ready | 58 | 56 | 29 | 93.59 mm | — |
| Ready with earlier wrist lift | 58 | 58 | 29 | 93.59 mm | 0 / 0 |
| Guarded cue with earlier lift | 41 | 41 | 21 | 93.59 mm | 19 / 2 |
| Contour check with earlier lift | 13 | 13 | 8 | 93.59 mm | 46 / 1 |

Among 144 draws with grip patches from saved table images, Ready
started 18 times and the contour variant twice. In a different room
with drawn fingers and 144 new seeds those counts were 40 and 11.
The two groups differ in more than grip appearance. Each draw starts
from the table inverse and zero pitch weight. The adjusted variants
assume a previous second lift of 1.75°, the largest nominal step, as
a stress case. They do not inherit another non-drop's inverse updates.
The adjustment alone increased peak motion by over 1 mm on 16 draws.

The [fixture](../../../scripts/bouncing/carried_score.py) prescribes
vertical ball motion while keeping the fingers attached in the table
render. The wrist render still uses the simplified ball and background.
There are nine motions ranging from holding still to lowering 11 cm in
170 ms. The hand stops translating by 360 ms. Images include blur,
camera timing, registration, lighting changes and loss. All controllers
receive camera observations and joint history through the normal fake
session. Only the evaluator sees the scripted trajectory and actual
simulated pose. No backpropagation or new hardware data.

Peak motion is the largest distance of the blade center from home
through 800 ms after nominal motion onset, before return. The reported
gap is ball-center distance along the face normal minus 26 mm, using
an infinite plane. Seed 238425 reached −2.02 mm for the first three
controllers. The contour check prevented that start. Seed 237621
still triggered all four controllers when the ball moved down at
0.26 m/s. Its contour variant reached 5.6 mm of clearance by this
measure. There is no grip collision model, finger geometry or contact
force. These tests cannot establish physical clearance, estimate
ordinary-use rates or measure how many true releases would be missed.

The [audit](../../../scripts/bouncing/carried_audit.py) checks scene,
timing, initial state and motion consistency. Prior is Ready, relative
changes only the wrist projection, guarded adds the paired boundary
rule and contour checks motion in local patches. All activations are
false starts by construction. Use the carried audit rather than the
ordinary drop score's early-start field.

From the repository root in PowerShell, with the private clocks,
wrist logs and held images in place

```powershell
$env:MUJOCO_GL = 'glfw'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$room = (Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)[9].FullName
.venv\Scripts\python -m scripts.bouncing.carried_score --study held20 --first 237600 --count 9 --background $room --out runs/desk/D56held20237600.json
.venv\Scripts\python -m scripts.bouncing.carried_audit @((Get-ChildItem runs/desk/D56*.json).FullName)
```

Repeat with the room index and study from each manifest row and
add `--transfer` for rows marked True. The published CSVs contain
derived numbers only.
