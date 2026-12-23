# Desk 28 · Why did the arm stay still?

Ready can lose a real release while waiting for the user. This round
fixes a reproducible timing problem and adds evidence for diagnosing the
next miss. A second release cue remains offline. No hardware was used.
Repeated physical bounces remain unverified.

## What changed in Ready

The old idle loop discarded all optical state after 270 feedback reads
(about nine seconds at 30 Hz). The display could still say **Drop now**
during reacquisition. There was also an independent ten-second timeout.

[Ready](../../../scripts/bouncing/ready.py) now keeps a recent two-frame
anchor or steady hold through that rollover in the automatic desk mode.
It refreshes on loss of that evidence, with a hard bound of 900 idle
reads. A forced refresh or idle timing gap clears a green prompt and
asks the operator to wait. The ordinary single-attempt timeout, active
timing limits, release detector, motor limits and learning rule are
unchanged. This addresses a blind interval. The old recordings cannot
establish whether the operator dropped during such an interval.

[Integration test](../../../tests/test_bounce_desk.py) with the Sandbox
fake and CL694, no survey or reference heights

- Two releases 10.3 seconds after green. Each had more than 300 idle
  exchanges without output. Both reached play, returned and replayed
  from disk with the checkpoint path exercised.
- A separate 70 ms gap while green cleared the prompt with unchanged
  targets. The next two attempts played and returned. Stopping at the
  final prompt preserved the earlier gap for replay.

The [idle record](../../../scripts/bouncing/waiting.py) keeps one local
`runs/ready/waiting/latest.json` after an automatic waiting window ends
with a lock but no activation or writes. Empty waits and clean stops
at a single intact hold leave the previous record alone. The file has
the blade reference, lock transitions, exit reason, selected camera
marks and timestamps. No pictures, motor targets or training labels.
An idle exit alone is insufficient evidence that the ball fell. If the
same window eventually plays, use the normal attempt log instead.

## Missing table frame experiment

[Dip](../../../scripts/continual/bounce_dip.py) tests a small matching
displacement after both views were quiet. The gap variant needs a blank
next table mark, stable blade and continued descent on a distinct wrist
exposure. The combined variant can also start early on the first dip.
Neither runs in Ready.

### Archived camera marks

Six selected drop windows and three hand-motion windows from an earlier
setup. No raw video, contact truth or synchronized encoder stream. We
estimated the blade center from five previous sightings and assumed a
90 px half span. For each window, 32 scheduling draws varied polling
phase, processing time and the starting point in 201 idle feedback
durations. Processing draws in ms were 5 ± 2.5 for table and 1 ± 0.3
for wrist, floored at 0.5. Times below are relative to a selected
table frame. The draws reuse the same physical event.

| Source and frame | Prior cues | Gap variant cues | Mean decision time when triggered |
| --- | ---: | ---: | ---: |
| observed 737 | 32 | 32 | +59.5 ms |
| observed 1136 | 32 | 32 | +58.8 ms |
| fall 807 | 0 | 0 | — |
| fall 868 | 0 | 32 | +81.2 ms |
| litmarks 3078, 3134 | 0 | 0 | — |
| fall 988, 1006, 1067 hand controls | 0 | 0 | — |

At 807 both cameras lost the ball. The two litmarks windows lacked a
stable pre-release lock. At 868 the ball moved about 6 px down in the
table view before disappearing for three frames. The wrist still saw
descent and an increasing apparent radius. The added cue produced a
first lift request in all 32 fake-bus replays of 868. The first draw
requested about −1.05° on each of three pitch axes at +80 ms.
This used the simulated home pose and stopped at the first write.
Actual impact timing and achieved movement are unknown.

### Hand-motion controls

400 synthetic optical sequences per row, seeds 148500–148899, alternating
20 and 30 Hz with independent clocks, jitter and intermittent missing
marks. Except for the first row, the table ball also disappears for
110 ms starting 18–110 ms into the motion. Counts are triggers.
All rows after the first two represent false starts.

| Motion | Ready | Combined | Gap only |
| --- | ---: | ---: | ---: |
| Fall | 393 | 393 | 393 |
| Fall with blank | 206 | 224 | 224 |
| Stationary | 0 | 0 | 0 |
| Lower 0.09 m/s | 1 | 1 | 1 |
| Lower 0.13 m/s | 4 | 8 | 4 |
| Lower 0.20 m/s | 46 | 75 | 51 |
| Lower 0.16 m/s with growing radius | 25 | 46 | 35 |
| Accelerating 55 mm hand movement in 160 ms | 138 | 152 | 151 |

The current detector also confuses a rapidly lowered ball with a drop.
These constructed challenges do not estimate how often that happens
during normal use.

### Did extra detections lead to useful strokes?

Rendered orange ball and paddle, local camera clocks, simulated joint
drives and contact physics. Suppress the table ball mark for 110 ms
starting 71–123 ms after release, after image processing. This isolates
a missing mark while preserving the wrist stream, blade and clocks.
This intervention does not simulate every effect of motion blur.
A repeat requires two active rises of at least 45 mm with upward
paddle speed above 10 mm/s and a settled return.

| Panel and controller | Starts | Up at first contact | Settled | Repeats | Repeats on changed drives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pilot Ready | 73 | 56 | 71 | 26 | 11 |
| Pilot gap | 79 | 57 | 77 | 26 | 11 |
| Check Ready | 74 | 57 | 71 | 23 | 12 |
| Check gap | 79 | 59 | 76 | 24 | 13 |
| Check gap frozen inverse | 79 | 59 | 76 | 25 | 13 |
| Check gap cold inverse | 79 | 0 | 76 | 0 | 0 |
| Check gap CL694 reset | 79 | 3 | 57 | 0 | 0 |
| Check gap passive | 79 | 0 | 76 | 0 | 0 |

Each panel has 96 attempts, including 48 with changed drives. Substituting
the last visible table height or the pending wrist estimate on the first
read also scored 26 pilot repeats each. The check gained one repeat on
the changed shoulder, displaced none and lost its entire gain when
excluding that group. The continuing, frozen and prior controllers each
scored three repeats on first attempts and nine across the first two
attempts per group in the check. Frozen gained one more repeat on the
partial drive. There is no demonstrated online learning gain here.
The extra triggers and false starts do not justify a new live release
rule. The next missing evidence is how far the loaded arm actually
travels between first output and impact.

## Reproduction

Run from the repository root. The waiting command reads only the new
local diagnostic. Archive commands need private numeric tracks and saved
idle durations. Add `--synthetic` to the synthetic motion screen or
rendered panels to substitute generated timing when local logs are
unavailable. Those results will differ.

```powershell
python -m scripts.bouncing.dip_audit waiting
python -m scripts.bouncing.dip_audit archive
python -m scripts.bouncing.dip_score archive
python -m scripts.bouncing.dip_audit fall blank carry nudge dropout lower_fast turn_down lurch --first 148500 --count 400
python -m scripts.bouncing.dip_score mask --first 149000 --count 4 --fps 20 --out runs/desk/dipmask149000.json
python -m scripts.bouncing.dip_score check --first 149400 --count 4 --fps 20 --reverse --out runs/desk/dipcheck149400.json
```

For each rendered panel, add 100 to the starting seed and pass
`--transfer` for changed drives. Repeat both with 200 added to the
respective seeds and `--fps 30`. Use a distinct output path each time.
