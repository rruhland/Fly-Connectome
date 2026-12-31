# CL1980 · Retain lateral preparation on likely low returns

**Try the locked settle controller in matched games.** At 115 historical CL1102 follow-ups it returned 102 legally, up from 97 for the combined CL1979 approach. All five rescues came at the second follow-up. Three had previously gone untouched. No nominal wins were displaced. On a different history, CL1970, four gains cost three existing wins. That history shares 24 cards and 31 exact forecasts with development. On its other 92 starts, both controllers scored 74 with 65 stable. The gains are strongest on lateral balls. Central responses and smoother movement still need work.

These are isolated, physically graded returns from earlier games. The experiment does not measure a rally length, altered future opponent actions, an advantage from continual updating or real-world transfer.

[Protocol](PROTOCOL.md) · [First revision](REVISION.md) · [Waiting for evidence](FOCUS.md) · [Reach](RANGE.md) · [Selection](SETTLE.md) · [Confirmation lock](CONFIRM.md) · [Counts, movement, audit](results.json) · [Checksums](files.sha256)

## Direct control

The [controller](../../scripts/continual/rally_handover_live.py) uses the CL1979 ordinary player with its public optical revisions, carried memory, CL1974 high approach and CL1973 low and wide motors. It still needs assisted optical ball tracks and the extra CL1962 overhead opponent view, 640 × 480 pixels with a delay of two reads. At recovery +8 it uses pictures through recovery +6, the current ball track and arm reference. The previously learned high motor retains its original activation above a predicted 1.16 m. Near centre and without a usable camera estimate it can leave the ordinary motion alone.

On ambiguous lower arrivals, the [new movement](../../scripts/continual/rally_handover_settle.py) prepares more of the elbow and defers the full turn to inward ball motion. Count reads from the public receipt. Preserve the old low turn when the inward sign agrees. Extend to 16 reads and a first packet below 1.19 m when the early lateral estimate is substantial or the packet is already near the net. Keep a turn open for longer if early motion is uncertain. While waiting, begin returning home after 14 reads. If still waiting after 22 reads, use clear lateral evidence to prepare again for a low or descending arrival. When the packet supports a turn but subsequent motion disagrees, start withdrawing.

For an early cue after a turn, the first camera projection can give an implausibly long time or an arrival below the table. Use a bounded provisional stroke while waiting for the fourth inward sample interval. On some still-implausible cues wait until the sixth. The new [readout](../../scripts/continual/rally_handover.py) learns forecast errors from later public optical measurements on CL909 only. Apply an update if the estimated arrival changes by at least .045 s. For newly prepared wide drives, reduce an excessively upward face through small coupled pan and roll changes using the earlier CL1065 fit. Check the original motor choice in parallel from the same public prefixes. If the older controller would already have selected a low or wide drive, retain that motor with the current reference. No future observation, hidden opponent or arm state, simulator feedback, branch search or backpropagation enters the deployed movement.

Use `rally_handover_live.library(files, 'settle')`, optionally passing the already acquired CL1979 library as `combined`. Instantiate `Controller(ordinary, library)` through the existing public view and receipt interface. The optional `existing_drive` method accepts the original drive type, forecast, current reference, two measured arm samples and limits. Its default leaves those drives intact. A replacement must consume only the current public inputs. No replacement was used for this study.

## Native comparison

On each historical approach, advance the arm from its measured initial state with the same speed and clearance checks and the archived public track. At the ordinary optical cue, grade the next return on the stock native court. Repeat the identical issued sequence on incoming heights −1 and +1 mm from the nominal cue state. Stable requires legal credit on all three. New preparation and clock rules are fixed during each comparison. The ordinary controller retains its historical optical updates. CL909 excludes the current game from new forecast fits. Prior motor practice has seen CL909. CL914 and CL1979 joint are development challenges. CL1102 original is disjoint by card from all three. Both confirmation histories were previously studied and informed the question.

| History | Joint legal / stable | Settle legal / stable | Gains / displaced | No timing update | No late preparation | Damped | Revisit active |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL909 practice, 159 | 148 / 140 | 155 / 146 | 7 / 0 | 151 | 153 | 153 | 156 |
| CL914 development, 113 | 104 / 98 | 108 / 101 | 4 / 0 | 107 | 108 | 106 | 108 |
| CL1979 joint development, 135 | 111 / 100 | 121 / 110 | 10 / 0 | 120 | 117 | 119 | 121 |
| CL1102 confirmation, 115 | 97 / 86 | 102 / 90 | 5 / 0 | 100 | 101 | 101 | 102 |
| CL1970 shared roster, 123 | 103 / 92 | 104 / 93 | 4 / 3 | 103 | 103 | 103 | 104 |

The last four columns give nominal awards. The final alternate revisits an active low or wide drive if timing changes by at least .09 s. Only two previously active low movements changed in primary, both from preparation differences on CL1979 joint. Both gained. No existing wide or high movement changed. The original historical players scored 135, 89, 111, 91 and 99 respectively. CL1970 used the earlier low player, CL1979 the combined player, the others the ordinary one.

On CL1102, contact rose from 107 to 111. Left of −.15 m went from 35 to 37 of 41, central replies stayed 23 of 25 and right of .15 m went from 39 to 42 of 49. First six games rose from 11 to 12 of 15. First follow-ups stayed 20 of 24. Five new and one lost stable return. The −1 and +1 mm totals rose from 96 to 101 and 97 to 100. CL1970 contact rose from 117 to 119. Left rose 33 to 36 of 41, centre fell 34 to 32 of 40 and right held at 36 of 42. Two displacements were on formerly skipped returns around .10 m lateral. A third came on a withdrawal with estimated .547 s remaining. First six games fell 28 to 27 of 33. First follow-ups rose 23 to 24 of 24.

Movement is a cost. On CL1102, over matched five-axis windows from recovery +4 to at most 46 reads after the cue, measured RMS speed increased from 1.296 to 1.348 rad/s, rapid reversals from 4.25 to 4.81 per second and jerk per speed from 948 to 975 s⁻². Normalized issued speed rose from .247 to .260, rapid reversals from .025 to .088 per second and jerk per speed from 1,639 to 1,856. A rapid reversal repeats a reversal within three reads, with both increments above .001. On CL1970 measured speed rose 1.326 to 1.381, rapid reversals 4.85 to 5.35 and jerk per speed 983 to 1,006. The damped alternative reduced some abrupt motion but lost two awards on each development history. No guard failures in the final comparisons.

## Earlier attempts and checks

The initial broad waiting posture scored 145 on practice against 148. Updating only implausibly early cues lifted that to 147. A partial withdrawal and correction of the face gave nine gains and eight losses. Moving only with stronger evidence gave 155, 105 and 115 on development, but still displaced two, one and four. A wider state gate then gave 152, 108 and 118. It could start a drive even as the arm withdrew. Reinstating the earlier motor bounds and requiring a real turn for an update protected those wins. The separate high conversion did not help. No further policy change followed the confirmation lock.

The [auditor](../../scripts/continual/rally_handover_audit.py) reissued 10,185 candidate sequences including 3,870 in the final five comparisons. Across all retained attempts, 13,308 height grades share identical branches where possible. The comparison code detects duplicate low command sequences by replaying separate copies, then issues actual actions one read at a time. The auditor checks even the aliases. Archived contact, awards and arm histories are checked independently. An initial CL1979 comparison stopped while checking extra archived writes after a native miss had already ended. The corrected check compares every common callback.

The [public replay](interface_settle.json) took 16,851 reads over the full joint transcripts with one opponent miss and four points without a playable feed. It used historical public optics and receipts throughout. Inside the 135 changed or matched windows it supplied the corresponding body measurements and compared 12,770 writes. A second complete issue reproduced actions, ordinary requests, view logs and carried memory. This checks the interface under prescribed observations. It does not predict the future play after any changed return.

## Reproduction

Use table-tennis 777098c8f6d93bbb4b7ed20e516b4257f662f0c7 with the pinned studies through CL1979 and CL1984 joint cuts. One numerical worker on CPU 2. About 868 CPU seconds for retained runs, plus inspections, a stopped joint check and test runs. No launcher, hardware, seed, roster, opponent, referee or simulator changes. Thirteen focused and earlier movement tests pass. For regeneration use a separate copy and remove generated outputs there. The confirmation lock pins the timed development reports. Retain them or compare the contents without timing and refresh those hashes in the scratch copy.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1980_rally_handover/files.sha256
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rally_handover.py tests/test_rally_extension.py tests/test_rally_canopy.py

# Regeneration only
for i in 909 914
do
  taskset -c 2 .venv/bin/python -m scripts.continual.rally_handover_source "$i"
done
for part in pilot release
do
  taskset -c 2 .venv/bin/python -m "scripts.continual.rally_handover_$part"
done
for i in 909 914
do
  taskset -c 2 .venv/bin/python -m scripts.continual.rally_handover_match "$i"
done
for part in joint range settle
do
  taskset -c 2 .venv/bin/python -m "scripts.continual.rally_handover_$part"
done
taskset -c 2 .venv/bin/python -m scripts.continual.rally_handover_issue settle
taskset -c 2 .venv/bin/python -m scripts.continual.rally_handover_confirm
taskset -c 2 .venv/bin/python -m scripts.continual.rally_handover_score
```
