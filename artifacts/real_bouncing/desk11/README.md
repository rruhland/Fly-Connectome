# Desk 11 · Does the online fit actually change movement?

## Archived practice

The [influence audit](../../../scripts/bouncing/influence.py) verifies the
recorded proposals and issued reference continuity, then reruns the
same optical samples, encoder positions and actual acknowledgements.
One shadow retains the original table inverse. A second freezes the
coefficients loaded at the beginning of the drop. A third starts with
the table fit and learns during the drop. All retain the
recorded observation pipeline and pitch settings. A change means that
at least one proposed joint increment differs by 360/4095 degrees or
more. This is a proposal comparison, before final bus rounding.

| Exchanges | Initial → final regression pairs | Active proposals | Changed vs table | Changed vs start |
|---:|---:|---:|---:|---:|
| 40 | 0 → 75 | 5 | 0 | 0 |
| 136 | 75 → 2,330 | 32 | 0 | 0 |
| 24 | 2,330 → 2,605 | 10 | 1 | 1 |
| 51 | 2,605 → 2,635 | 3 | 0 | 0 |

The single difference was 0.220° at 234 ms after activation. The fresh
online shadow reproduced all 50 active proposals. The count
of stored observations can increase even when the control decision
stays identical. The four archived recordings predate desk Ready. These
replays cannot establish what the ball or arm would have done following
a different proposal. No devices were accessed.

## Readout experiment

[CL694](../../cl694_encounter_repeat/README.md) saw the first difference
after first contact in all six table-start wins. The desk adaptation
has two time bases. The table player internally advances at 60 Hz and
the physical inverse trains on completed 30 Hz references. Their joint
history, tracking error and recent action can differ, particularly when
a pitch request is amplified or clipped.

The [experimental correction](../../../scripts/continual/bounce_residual.py)
keeps the table readout on its original state. Only the coefficient
difference from table memory reads actual acknowledged history. The
experiment also scales the difference by one half to account for two
internal ticks and by a further 1/2.5 on the three amplified pitch
channels. This linear approximation cannot undo clipping. No virtual
movement enters the fit. The measured-only and scale-only arms isolate
the two changes.

The [matched test](../../../scripts/bouncing/residual_score.py) uses
[Desk 10](../desk10/README.md) response-dependent camera timing, loaded
drive offsets, finite paddle, noisy delayed marks and fake Sandbox
exchanges. Four drops per profile on each of 12 ordinary and 12 changed
drives. The alternate panel changes grip geometry, limits and loads.
Controllers carry independent histories across profile changes in each
panel. New starts repeat the table fit on every drop. Frozen retains the
table inverse. All use the same pitch adaptation rule.

| Method, 96 drops | Up | Assisted 12–20 cm rises | Returned | Repeat with return | Changed panel repeats | First two after switches |
|---|---:|---:|---:|---:|---:|---:|
| Current online | 57 | 38 | 92 | 16 | 7 | 8 |
| Measured and scaled | 57 | 35 | 91 | 16 | 7 | 8 |
| Scale only | 56 | 36 | 91 | 18 | 8 | 8 |
| Measured only | 53 | 34 | 91 | 14 | 6 | 5 |
| New start | 57 | 36 | 92 | 19 | 10 | 9 |
| Frozen | 57 | 36 | 92 | 20 | 10 | 9 |

Up means a first hit with blade speed above 10 mm/s. Repeat requires
two active rises of 45 mm or higher with that speed. Return requires
a confirmed arrival and settling within 1.5° of home. All roles saw
94 releases. The combined change gained three repeat-and-return cases
and displaced three vs current online. From the earlier private 2,635-pair
checkpoint the same comparison scored 17 vs 18, gaining two and losing
three. Keep the existing inverse in Ready.

For new starts, 45 of 96 target sequences differed from frozen. The
first difference occurred at a median 500 ms from release, never before
the first hit and only 21 times before a second hit. With carry, 59
differed, 52 before the first hit. The combined variant differed on
90, 74 before first contact. In independent closed loops earlier pitch
settings may have diverged too. Restricting the comparison to equal
pitch weights gives 44 changes in 81 matched drops for carry and 78 in
84 for the combined variant. The greater number of early differences
did not produce a reliable gain.

## Reproduction

The first command requires private local recordings. The others require
the sibling Sandbox test fixture and the project Python environment.

```powershell
python -m scripts.bouncing.influence (Get-ChildItem runs/ready/drops/*.json).FullName
python -m scripts.bouncing.residual_score --out runs/desk/resdev98800.json
python -m scripts.bouncing.residual_score --first 98900 --transfer --out runs/desk/resdev98900.json
```

## Timing a later strike

A separate development check increased the existing pitch damping
during a drop once two encoder samples showed upward travel. Second
contact tilt fell from 1.89° to 1.56° on the original drive panel and
from 3.39° to 2.67° on the changed drives. Repeats with return fell from
16 to 14. Blending the lift targets back toward home during visible
ascent reached 17. Neither change was adopted.

The [follow-up timing](../../../scripts/continual/bounce_follow.py)
experiment watches the two most recent usable heights among five
camera samples. A rise over 8 mm in 15–100 ms switches the player to
a shorter horizon on subsequent arrival estimates for this attempt.
The desktop release detector still has to observe the initial descent.
The cue does not label contact or request a joint movement. The table
player receives its own deadline, advanced four additional 60 Hz ticks
and clamped to the present as in Desk 01. No claim of a fixed 67 ms
change in physical motion follows from this adjustment.

On the 96 development drops, delaying by two ticks yielded 11 repeats
with return. No additional shift gave 16, advancing two gave 19 and
advancing four gave 23. The last choice also increased edge losses
from 67 to 74. On two disjoint 96-drop panels starting at 99000 and
99100 the four-tick change gave 39 vs 37 with carry and 55 vs 43 with
frozen table coefficients. Restarting the online fit from table on
each drop gave 58. With a private checkpoint start, four ticks gave
37 vs 36. The first panel alone lost five repeats for both carried
starts. This exposed a large difference between carrying the entire
learning history and starting a fresh competition.

## Trusting a learned movement on this attempt

The recheck experiment stores the accumulated motor regression, count and
lifetime comparison statistics. Each attempt in this variant begins with
the original table readout. The [competitive inverse](../../../scripts/continual/bounce_compete.py)
tests the pooled fit against the table fit on each newly completed
interval before training on it. For each horizon, only the differences
in evidence and count since the start of this drop set the mixing
weight. Thus the first confirmed movement can supply evidence about
an existing fit. Saved experience can affect subsequent commands on
the same attempt. No prior pose, timing, or optical cue carries forward.
This differs from [Control 18](../control18/README.md), which transferred
confidence without retaining the fitted movements.

On the same 192 timing trials, using current-drop evidence and the
four-tick advance gave 53 repeats with return. Capping this evidence
by the lifetime weight also gave 53. Multiplying lifetime weight by
0.2 gave 50. Including 5% of the older evidence and count gave 44.
We chose current-drop evidence for a new comparison.

## Confirmation and controls

Two more panels used eight drops per drive and the same seeds across
roles. All saw 189 releases on 192 attempts. None triggered before
release. Changed reports repeats with return on the second panel alone.
Switch uses the first two attempts after each profile change. Triple
counts three assisted rises on one drop without a return requirement.
The broken control rotates the labelled command one axis during fitting
and competition. It retains ordinary measured feedback and commands.

| Variant | Up | Band | Returned | Repeat with return | Changed | Switch | Triple |
|---|---:|---:|---:|---:|---:|---:|---:|
| Desk 10 online | 106 | 76 | 185 | 45 | 23 | 10 | 4 |
| Recheck alone | 115 | 70 | 184 | 43 | 24 | 11 | 4 |
| Advance alone | 101 | 73 | 184 | 47 | 26 | 8 | 2 |
| Recheck and advance | 115 | 75 | 184 | 60 | 33 | 12 | 4 |
| New start each drop with advance | 115 | 78 | 185 | 59 | 34 | 13 | 5 |
| Frozen without advance | 115 | 69 | 185 | 38 | 21 | 9 | 3 |
| Frozen with advance | 115 | 77 | 185 | 60 | 35 | 13 | 5 |
| Broken with recheck and advance | 115 | 76 | 184 | 59 | 34 | 13 | 3 |
| Cold with advance | 0 | 0 | 184 | 0 | 0 | 0 | 0 |
| Original CL694 reset | 2 | 0 | 133 | 0 | 0 | 0 | 0 |
| Passive | 0 | 0 | 184 | 0 | 0 | 0 | 0 |
| Desk 10 private start | 105 | 75 | 184 | 46 | 23 | 10 | 4 |
| Recheck and advance, private start | 115 | 75 | 184 | 61 | 33 | 13 | 4 |

Compared with Desk 10, rechecking and advancing gained 25 and displaced
10 repeats with return from table memory, and gained 23 and displaced
eight from the private start. The table-start improvements were +5 and
+10 on the two panels. Active upward hits after the first increased from
199 to 242. Edge losses stayed at 144 and target-height rises fell by one.
The same timing with a frozen motor gained six and displaced six against
the combined version. The combined version differed from frozen on 154
target sequences, with median first difference at 267 ms. The fitted
coefficients influence control but the benefit here is consistent with
the optical timing and reduced reliance on old experience. This is no
demonstration that true response learning beats shuffled assignments,
or that the real arm can sustain a rally.

Run the development timing check with `--timing` on 98800 and 98900,
the latter with `--transfer`. The confirmation commands are

```powershell
python -m scripts.bouncing.residual_score --timing --check --count 8 --first 99000 --out runs/desk/follow99000.json
python -m scripts.bouncing.residual_score --timing --check --count 8 --first 99100 --transfer --out runs/desk/follow99100.json
python -m scripts.bouncing.residual_score --recheck --count 8 --first 99200 --out runs/desk/recheck99200.json
python -m scripts.bouncing.residual_score --recheck --count 8 --first 99300 --transfer --out runs/desk/recheck99300.json
```

## Slow drive failure

The same unconditional recheck lost nine repeats with return on a
separate 160-drop stress test. Half the drops used wrist-only response.
The other half used partial or weak response. Repeats with return fell
from 43 to 34, with eight gains and 17 losses. The net loss was on the
partial drive alone, from 25 to 16. Wrist-only scored 11 both ways,
weak scored seven both ways. The frozen table with advance scored 23.
Up fell from 78 to 70 and assisted target-height rises from 35 to 31.
Both online versions returned 152 times. The private start fell from
41 to 35. On these drives, evidence collected across attempts mattered.

Use the pitch response that already determines camera timing. Keep
pooled confidence on the first attempt and when the last usable signed
pitch travel was at most 0.65° after roughly 100 ms. Above that, recheck
confidence with the new drop. Both paths keep updating the same motor
memory and advance the deadline after an optical rise. The controller
gets no drive identity. On the two development sets above this choice
scored 63/192 and 62/160. Always keeping confidence with advance scored
47/192 and 63/160. Merely switching confidence without advancing when
the response was low scored 59/192 and 41/160.

```powershell
python -m scripts.bouncing.residual_score --recheck --slow --count 40 --first 99400 --out runs/desk/slowcheck99400.json
python -m scripts.bouncing.residual_score --recheck --slow --count 40 --first 99500 --transfer --out runs/desk/slowcheck99500.json
```

## Fresh drops with the conditional rule

These are new flight and load draws from the same profile families.
Each controller saw the same sequence of conditions and learned only
from its own attempts. Each panel started independently. The general
panels had 183 detections in 192 drops and the slow panels had 160 in
160. The conditional controller had no early triggers in either set.
The table counts drops with at least two assisted rises and a settled
return. Switch counts the subset immediately following profile changes
as above, with 44 general and four slow opportunities.

| Controller | General | Changed subset | Switch | Slow | Changed subset | Switch |
|---|---:|---:|---:|---:|---:|---:|
| Desk 10 | 51 | 24 | 8 | 36 | 14 | 2 |
| Conditional | 59 | 31 | 8 | 43 | 18 | 2 |
| New start each drop | 65 | 33 | 9 | 16 | 9 | 2 |
| Frozen with advance | 65 | 33 | 9 | 17 | 9 | 2 |
| Frozen without advance | 51 | 23 | 8 | 18 | 9 | 1 |
| Broken with conditional rule | 63 | 32 | 10 | 47 | 22 | 2 |
| Cold | 0 | 0 | 0 | 0 | 0 | 0 |
| Original CL694 reset | 0 | 0 | 0 | 0 | 0 | 0 |
| Passive | 0 | 0 | 0 | 0 | 0 | 0 |
| Desk 10 private start | 49 | 23 | 6 | 36 | 13 | 2 |
| Conditional private start | 58 | 29 | 7 | 48 | 22 | 2 |

From table memory the conditional rule gained 19 and lost 11 general
successes vs Desk 10, then gained 15 and lost eight on slow drives.
From the private checkpoint the counts were +18/−9 and +19/−7.
Compared with frozen with advance, the table start gained six and
lost 12 general successes, then gained 27 and lost one on slow drives.
The slow-drive improvement over Desk 10 came from partial (18 → 22)
and weak (10 → 15) profiles. Wrist-only fell from eight to six of 80.

| Table start | Up | Assisted 12–20 cm rises | Returned | Triple | Edge losses |
|---|---:|---:|---:|---:|---:|
| General Desk 10 | 122 | 84 | 180 | 4 | 146 |
| General conditional | 121 | 81 | 180 | 4 | 149 |
| Slow Desk 10 | 88 | 33 | 152 | 1 | 114 |
| Slow conditional | 84 | 32 | 152 | 1 | 110 |

Desk Ready adopts the conditional rule for the repeat-and-return
improvement across both panels and both starts. First-hit timing,
target height and recovery still need work. The target sequences differed
from frozen on 152 general and all 160 slow attempts, but rotating the
labels beat the real assignment by four drops on each set. A benefit
from changing the readout is plausible even with wrong labels. These
results do not establish that learning the correct joint relationships
improves bouncing. No new physical test has run.

```powershell
python -m scripts.bouncing.residual_score --conditional --count 8 --first 99600 --out runs/desk/finalDev99600.json
python -m scripts.bouncing.residual_score --conditional --count 8 --first 99700 --transfer --out runs/desk/finalDev99700.json
python -m scripts.bouncing.residual_score --conditional --slow --count 40 --first 99800 --out runs/desk/finalSlow99800.json
python -m scripts.bouncing.residual_score --conditional --slow --count 40 --first 99900 --transfer --out runs/desk/finalSlow99900.json
```

Private comparisons pass the local 2,635-pair memory as `initial` to
`evaluate` with only the prior and relative roles. No personal recordings
or learned checkpoint are included here.
