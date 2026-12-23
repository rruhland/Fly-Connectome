# Desk 57 · Distinguishing a carried ball from a release

Ready now checks for matching motion around a held ball before accepting
a table or paired release cue. In the largest false start from
[Desk 56](../desk56/README.md), dim regions near the ball moved down
together but the texture cutoff excluded them. The [new detector](../../../scripts/continual/bounce_grip.py)
compares the hand and ball in registered patches. It lowers the local
contrast cutoff from 5 to 1.75 while retaining the correlation and
agreement checks. It also checks finger motion and horizontal contrast.
Evidence of attachment clears the hold before any stroke starts. It
never changes a stroke in progress. Missing image evidence leaves the
existing release decision alone.

[Scores](scores.csv) · [Release styles](styles.csv) · [Panels](panels.csv)

| Simulated outcome | Previous Ready | Immediate check |
|---|---:|---:|
| Activated on 432 non-drops | 70 | 7 |
| Activated on 432 releases | 398 | 374 |
| Upward first contacts | 249 | 229 |
| Two assisted hits and settled return | 147 | 137 |
| Three assisted hits and settled return | 23 | 21 |
| Repeat returns on the first two per group | 28 | 26 |
| Repeat returns on changed grip panels | 77 | 70 |

The tradeoff is fewer accidental strokes at the cost of some genuine
releases. Of 144 drops with fingers still, both detected 139. Of 144
withdrawals the counts were 141 and 138. Of 144 with a hand following
the ball the counts were 118 and 97. Release from stillness. The new
check caught the 93.59 mm false movement in draw 237621. False starts
remain possible. The highest remaining simulated blade travel on
non-drops was 47.78 mm. No physical clearance or bounce is established.

The first two sets reused the previous non-drop scenes, including the
two failures that informed the change. The final set used fresh seeds
and saved grip patches in the second room. Its false starts went from
12 to zero and its repeats from 45 to 43. These stress sets do not
estimate household probabilities. Every drop starts from the same
table prior, with no prior response weight. The experiment isolates
perception and does not measure continual transfer. Motor commands
and constraints are unchanged. The stronger wrist projection stays
offline. A second-frame review recovered some real release cues but
also reinstated a false start, so it is simulation only.

The [evaluator](../../../scripts/bouncing/grip_motion_score.py) pairs
each held scene with a simulated free release from the same pause.
The [audit](../../../scripts/bouncing/grip_motion_audit.py) checks
pre-release camera marks, drive, timing and initial state. Only public
camera features enter the detector. The live log stores scalar grip
evidence under `grip1` for replay. Earlier recordings keep their old
detector. The simulation does not charge the added feature computation
to its modeled camera delay.

Use the zero-based sorted room image index, first seed, study and count
in the panel manifest. Add `--transfer` where indicated. Example from
the project root in PowerShell with the local recordings available

```powershell
$env:MUJOCO_GL = 'glfw'
$room = (Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)[9].FullName
foreach ($study in 'held20','fall_held20') {
    .venv\Scripts\python -m scripts.bouncing.grip_motion_score --study $study --first 237600 --count 9 --background $room --out "runs/desk/D57$study-237600.json"
}
.venv\Scripts\python -m scripts.bouncing.grip_motion_audit @((Get-ChildItem runs/desk/D57*-237600.json).FullName)
```

In the initial study relative is immediate and original uses the
higher texture cutoff. In the review sets instant is immediate and
relative also permits a second-frame check. Prior is the previous Ready.
