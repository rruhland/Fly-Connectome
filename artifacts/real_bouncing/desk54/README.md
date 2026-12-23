# Desk 54 · When to relearn the arm's response

**Keep the existing Ready behavior.** The new rule improved some second
strokes after a simulated change of load. It had no evidence to change
the initial lift on any of the four archived physical attempts. In the
independent control comparison, freezing the table inverse still scored
one more repeat than updating it. All 544 new drops were rendered. No
arm, camera, live checkpoint or calibration file was accessed for control.

## Physical evidence

The [archive audit](../../../scripts/bouncing/resume_audit.py) reads the
saved exchanges in order. It asks when a subsequent command could first
have used a measurement from the completed exchanges. The old logs
predate this rule. Terminal readbacks after the last choice cannot
influence a command. Times are relative to activation, except the
median sample-to-acknowledgement duration.

| Earlier drop in recording order | Active exchanges | Median acknowledgement (ms) | First wrist lift ≥0.2° (ms) | First usable decision (ms) | Signed pitch travel (°) |
|---|---:|---:|---:|---:|---:|
| 1 | 5 | 7.37 | — | — | — |
| 2 | 32 | 7.44 | — | 133 | 0.00 |
| 3 | 10 | 7.96 | 133 | 166 | 0.26 |
| 4 | 3 | 7.57 | — | — | — |

The third drop is the only trace with sustained wrist travel. The
133 ms figure is a sampled threshold crossing. It includes time until
a substantial command was sent. It cannot identify the drive delay
on its own. See [Desk 49](../desk49/README.md) for the other axes.
The logs do not establish whether output limits, loading or feedback
account for the lack of motion. Both informative rows give a response
weight of zero, the default on opening Ready.

## What the learner sees

Ready keeps CL694 inverse statistics across sessions. At each new
Ready pose it clears the joint response window and the previous
pitch weight. Within a session the latter comes from summed encoder
travel in the direction of the first substantial acknowledged pitch
target after about 100 ms. It affects the common pitch correction,
reuse of earlier lift increments, confidence in the inverse and the
visual release cue. [Desk 40](../desk40/README.md) tested clearing
those effects together.

The [new projection](../../../scripts/continual/bounce_resume.py)
uses the same travel calculation on the completed prefix of the
current stroke. It waits for a target of at least 1° and a reading
83–117 ms later. It measures change from the loaded starting sample,
ignores implausible jumps and uses the first informative estimate
for the rest of the stroke. Travel up to 0.65° gives zero weight.
Travel of at least 1.45° gives full weight. The intermediate region
is linear. The one-sided version can only decrease the old weight.

This changes the pitch projection inside CL694's direct joint
controller. Release, previously applied commands, inverse updates
and final joint limits are untouched by the new estimate on that
drop. The controller uses only public camera and joint history.
No impact labels, simulator state, backpropagation or calibration
actions enter the learner. Only the offline evaluator scores contacts.

## Comparisons

[Panel manifest](panels.csv) · [Scores](scores.csv) ·
[Paired outcomes](pairs.csv) · [Changed returns](changes.csv)

The [evaluator](../../../scripts/bouncing/resume_score.py) uses
[recorded camera clocks](../desk50/README.md), two saved room
backgrounds, shutter blur, paired simulated views and a delayed fake
motor bus. Every panel runs four drive groups in sequence. Each
group has five or six drops. The trials vary grip, lag, noise, rate,
lost observations, joint clearance and restricted axes. History
continues through the group changes unless explicitly cleared.
The evaluator starts each attempt at home. It checks matched initial
scenes, acquisition and timing within each draw.

A repeat requires two assisted contacts and a settled return. Each
assisted contact requires an active controller, upward surface speed
above 10 mm/s and at least 45 mm of rise. Passive contacts can occur
between assisted hits. Triples require three assisted hits and return.
These are simulated outcomes, not consecutive rally counts.

### Separate the camera effect

In the 80 pilot draws only regular Ready contributed history to the
next draw. All restart variants kept identical inverse memory and
cleared the response window. Resetting the pitch weight gave 29
repeats. Restoring it gave 30. Restoring its motor and confidence
effects while keeping the edge cue enabled gave 31. Restoring only
the visual gate gave 27. The full restoration gained five and lost
four against reset. Its net fell to −1 when excluding the strongest
drive group.

### Change pitch during a stroke

The next 192 draws also forked regular Ready history before each
drop. The second half used different drives and a different room.

| Starting state | Repeats | Triples | First two drops per group | Changed grip panels |
|---|---:|---:|---:|---:|
| Regular Ready | 68 | 9 | 21 | 34 |
| Restart with inverse only | 65 | 13 | 24 | 32 |
| Restart with inverse and pitch | 68 | 9 | 21 | 34 |
| Inverse only, update pitch during stroke | 62 | 17 | 23 | 34 |
| Inverse and pitch, update during stroke | 72 | 14 | 25 | 35 |

For the last row, 155 drops supplied an estimate. Relative to
restoring pitch without refreshing it, commands changed on 73 drops.
All 73 first differences came after the first contact.
Five new repeats displaced one earlier repeat. All five
gains followed overestimates of travel. Four were on the first draw
of a group. This observation motivated the one-sided rule.

### Independent learners

In the 80 controls, the restart with pitch and current feedback
scored 37 repeats and nine triples. Frozen and fresh table inverses
each scored 38 and nine. A broken update control scored 37 and
nine. Cold, original reset and passive hold each scored zero
repeats. Regular Ready had 37 repeats and six triples. These scores
support the table initialization. They do not show a repeat advantage
from ongoing inverse updates.

Finally, in 192 new draws each learner kept its own history. Both
refresh variants kept the full response window across attempts,
as Ready does within one session.

| Policy | Triggered | Rising at first hit | Settled | Repeats | Triples | First two | Changed grip |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ready | 171 | 120 | 167 | 72 | 15 | 19 | 36 |
| Clear window and pitch every drop | 172 | 123 | 168 | 71 | 12 | 21 | 32 |
| Refresh | 171 | 120 | 167 | 74 | 16 | 20 | 35 |
| Only reduce pitch weight | 171 | 120 | 167 | 74 | 15 | 21 | 35 |

Refresh gained four and lost two repeats. Only reducing the weight
gained three and lost one. Each retained one net gain when its
best group was removed. Both lost one on changed grip panels.
There was no gain in rising at first hit. This leaves the first
lift unresolved and provides too little evidence to persist a
possibly stale pitch weight across real sessions.

## Reproduction

Each manifest row uses one of the two zero-based indices in sorted
local held images. Example in PowerShell from the repository root

```powershell
$env:MUJOCO_GL = 'glfw'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$room = (Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)[9].FullName
.venv\Scripts\python -m scripts.bouncing.resume_score --study pilot20 --first 230500 --count 5 --background $room --out runs/desk/D54pilot20230500.json
.venv\Scripts\python -m scripts.bouncing.resume_audit runs/desk/D54pilot20230500.json
.venv\Scripts\python -m scripts.bouncing.resume_audit --archive @((Get-ChildItem runs/ready/drops/*.json | Sort-Object Name).FullName)
```

Add `--transfer` for rows marked True. Pass all four files from one
study to the audit for the pooled score. Local backgrounds, clocks,
physical logs and full simulator traces stay local.

In the CSVs, `prior` means Ready, `relative` clears window and pitch,
`resume` restores pitch only, `motor` and `optical` split the effects,
`online` refreshes from zero, `warm` refreshes from the last estimate
and `weaker` only reduces it. In controls, frozen, fresh, broken and
cold use the same refresh as warm. Scores compare against relative.
Pairs include comparisons with Ready and the controls. `without_best`
removes the single most favorable panel and drive combination
before summing the remaining paired differences across the study.
`restored` counts positive initial weights, `observed` counts refresh
estimates including zero, and `changed` counts repeats in transfer
panels. Changes list affected draws against Ready for both refresh
rules where available. Group indices start at zero.
