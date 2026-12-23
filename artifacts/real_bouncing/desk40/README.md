# Desk 40 · Does the last drop help the next one?

**Offline only.** In 120 rendered trials, Ready achieved two assisted
hits and a settled return on 49 drops. Freezing the table inverse also
gave 49. The clearest effect appeared on longer runs. Resetting the
feedback about how far the lift joints had moved cut three-hit returns
from 12 to 3. All nine losses came in the 30 FPS panels. The four
physical attempts saved on this machine did not improve first-drop
success in simulation. Leave Ready and its checkpoint format unchanged.

## What the comparison measures

The [evaluator](../../../scripts/bouncing/donor_score.py) forks the
completed history of the [Desk 39](../desk39/README.md) controller
before anyone sees the next release. Only that controller contributes
experience to the following draw. The other runs use the same seeded
body, initial scene and camera schedule, then act independently with
their own feedback. This measures the marginal effect on the next
drop. A series in which another controller learns from its own choices
could produce different results.

The trial uses public joint samples, acknowledged references and camera
observations. The evaluator alone sees impact speed, rise and the
simulated drive. No backpropagation. The 888 draws across 18 panels
include acquisition failures and missed releases. Each paired run can
change the future images through its actions. Numeric trials supply
camera marks directly. Rendered trials process two synthetic streams
with blur, simulated fingers, a local still as background and archived
camera clocks. The slow wrist drives fit the same short physical trace
in [Desk 38](../desk38/README.md). They describe alternatives for one
arm with no modeled shoulder or elbow travel. They cannot establish
the actual delay or available paddle force.

A repeat requires at least two active hits with upward paddle speed
above 10 mm/s and a subsequent rise of at least 45 mm each, plus a
settled return. Three-hit returns use the same rule with three hits.
Passive impacts may intervene. A repeat does not imply a continuous
rally. The controller runs once per drop and starts at home each time.

## Which memory matters?

| History at the start of the draw | Numeric repeats / 144 | Rendered repeats / 120 | Rendered triples | Ready gained / lost repeats in rendered trials |
|---|---:|---:|---:|---:|
| Ready (`prior`) | 78 | 49 | 12 | — |
| Clear all three (`relative`) | 63 | 48 | 4 | 5 / 4 |
| Clear inverse and confidence (`new_motor`) | 71 | 49 | 11 | 0 / 0 |
| Clear response bank (`new_window`) | 78 | 49 | 12 | 0 / 0 |
| Clear last pitch weight (`new_pitch`) | 71 | 47 | 3 | 6 / 4 |
| Reopen Ready with inverse only (`restart`) | 71 | 48 | 4 | 5 / 4 |
| Frozen table inverse | — | 49 | 11 | 0 / 0 |
| Cold, original table reset or passive hold | — | 0 each | 0 each | 49 / 0 each |

The pitch weight comes from signed encoder travel roughly 100 ms
after a sizable target. It affects pitch correction, trust in earlier
evidence and release handling. Clearing it changes all of these
together. The response bank estimates joint dynamics separately.
These results give little reason to persist that bank across sessions.

Ready acquired 119/120 rendered scenes, triggered on 108, rose at
first contact on 71 and settled on 106. The first two drops per drive
produced 18 repeats versus 19 with all history cleared. Transfer cases
produced 24 versus 25. Removing the best drive group erases Ready's
one-repeat net advantage. Twenty FPS gave 10/45 repeats and 30 FPS
gave 39/75. Drive profiles, seeds and drop heights also differ by rate.
The comparison cannot isolate the effect of faster cameras.

## One recent attempt or pooled experience?

[Shadow learners](../../../scripts/continual/bounce_donor.py) receive
the same observed endpoints, validity masks and acknowledgements as
Ready. One fits only the last attempt with completed updates. Another
shifts the historical command labels by one joint. The latter keeps
the real confidence, observation counts and input moments. Both use
true labels during the evaluated attempt. The evaluator checks that
the rotated learner saw identical input moments and interval counts.

| Inverse history | Mixed numeric / 192 | Wrist numeric / 96 | Wrist rendered / 64 |
|---|---:|---:|---:|
| Ready | 100 | 50 | 20 |
| Remove latest informative attempt | 99 | 50 | 20 |
| Latest informative attempt only | 98 | 44 | 19 |
| Clear inverse and confidence | 98 | 44 | 20 |
| Rotate historical labels only | 101 | 51 | 19 |
| Clear accumulated confidence only | 99 | 44 | 19 |

On numeric wrist trials, pooling gained seven repeats and displaced
one versus clearing the inverse and confidence. After removing the
best drive group the net gain was four. Removing only the latest
attempt changed no repeat outcomes there. On rendered wrist trials
there was no repeat gain over clearing the inverse and confidence.
The one win over rotated history disappeared without the best group.
The evidence does not establish that correct joint association drives
the repeat advantage or that every new attempt improves the learner.

## First drop with the physical checkpoint

The local four-attempt record ends at 2,635 completed axis/horizon
updates. The shortest horizon has only 49 observations. Its initial
mixing weight is about 3.3%. The evaluator reads the checkpoint once
and reinstates it for every independent first drop. It clears pitch
and response history. Simulated updates never enter the file.

Against starting with CL694 alone, issued target traces first differed
before the comparison's first contact in 43 of 272 numeric trials.
They differed later or without a comparison contact in 131 and agreed
in 98. Each controller returned after repeats on exactly the same
73/144 mixed and 46/128 wrist draws. Erasing saved confidence alone
also gave those totals. More direct evidence of movement under load
would be needed to establish a physical benefit.

## Reproduction

[Scores](scores.csv) gives one row per seed block and role. Use the
listed count per drive. Set `--transfer` and `--reverse` as indicated,
and `--synthetic` for rows with recorded equal to zero. Wrist studies
construct the four fits in fixed order after selecting frame rates.
Mixed panels omit `--fps`. For rendered rows pass the listed rate
and the tenth sorted held still as `--background`. The archive and
loaded studies require `--checkpoint` pointing to the local
profile directory's learner.npz. The private images, timing records
and learned state stay local. The synthetic example works without them.

```powershell
python -m scripts.bouncing.donor_score credit --first 195200 --count 8 --reverse --synthetic --out runs/desk/donorcredit195200.json
python -m scripts.bouncing.donor_audit runs/desk/donorcredit195200.json
python -m scripts.bouncing.unwind_audit runs/desk/donorcredit195200.json
```

The [audit](../../../scripts/bouncing/donor_audit.py) checks inherited
counts and response context. It reports repeat gains and losses from
Ready's perspective. The last column removes the best drive group
within that block. Early counts the first two draws per drive and
changed counts repeats on transfer draws. Before and later count
first target differences relative to the other role's first contact.
