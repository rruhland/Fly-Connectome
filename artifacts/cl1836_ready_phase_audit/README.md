# CL1836 · Did phase tracking lose a rise while the flight stream stayed live?

[Download the offline reader](ready-phase-audit.zip) · [Quick start](START.md) ·
[Protocol](PROTOCOL.md) · [Timing follow-up](TIMING.md) · [Measurements](results.json.gz)

**Use the reader to review your saved Ready v3 desk logs.** It separates
unusually large detections from a loss of flight measurements, then checks
the next two camera observations for evidence of a rise. It runs locally,
uses only Python 3.10+ and issues no commands. The ZIP includes three
synthetic examples. No new recording is required.

**A positive flag cannot establish ball identity.** In one simulated test,
shifting both side measurements by a full ball radius still produced a flag
44 times in 72 challenges. Every one of the 13 originally supported rises
survived at least one such shift. Keep this diagnostic offline.

## What happened on the actual arm

[Desk 65 public extracts](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65)
cover eight recorded Reactive 8 activations. Twelve early enlarged detections
on seven activations had a reconstructed position and cleared phase history.
Five runs had two enlarged marks in succession. Join by consuming read time
to include feedback polls without an image. Times below are milliseconds
from recorded activation or elapsed ages in milliseconds.

| Attempt | First normal side read | Pre-loss frame age at prior poll | Its age now | Gap then → next, held radii | Next read |
| --- | ---: | ---: | ---: | ---: | ---: |
| 51 | 133.73 | 85.07 | 118.58 | 2.379 → 3.744 | 166.86 |
| 52 | 133.12 | 78.99 | 111.99 | 2.105 → 3.561 | 166.64 |
| 53 | 166.87 | 112.24 | 145.59 | 2.361 → 3.797 | 200.14 |
| 54 | 166.64 | 80.59 | 114.07 | 2.962 → 4.816 | 199.67 |
| 57 | 99.72 | 77.43 | 110.78 | 2.901 → 4.043 | 133.23 |

All five had side face, position and wrist flags on both ordinary frames.
On 57, the gap had already increased from 2.672 to 2.901 while a slope
starting before the interruption indicated descent from 7.991. Gap is
relative to the moving face. This cannot settle the absolute direction.
[CL1685](../cl1685_desk_rise/README.md) previously counted favorable gap
changes. The current question is whether a second, independently timed
camera supports a rise while measured flight stays available.

The logger's wrist stamp must be later than the side stamp minus 65 ms.
For these five first normal frames that lower bound was 12.23–35.07 ms
after the last pre-loss read, so the wrist image differs from the original
pre-loss one. It can still repeat the wrist image from the last enlarged
frame. Upper bounds on its age at the first normal read range from 79.69
to 98.80 ms. The public CSV lacks individual wrist times, wrist centers,
absolute side centers and relay receipts. **The two-view test cannot be
scored on these public physical records.** No private files were used.

## What the reader can check on a full numeric record

The reference for this reader is [real-bouncing at aa3cc1bef6b0](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts).
The scorer pins its source files and the two public CSVs.

1. [Ready](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/ready.py#L134-L144)
   uses completed detections at the feedback read. [DeskFrames](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/desk.py#L170-L223)
   can reuse a wrist exposure or choose one up to 50 ms after the side
   stamp. Check each against its own completion and read time. Host age
   excludes unknown camera delay.
2. On activation the registered side center and reconstructed height encode
   the [vertical scale](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_desk.py#L102-L136).
   Recover radius as .020 × (survey blade y − side ball y) divided by
   (point z − center z + .026). Require two usable points with consistent
   radius within the recorded desk geometry. Earlier unavailable scale
   remains unavailable. Inconsistent records are skipped. The point
   repeats the side estimate, so it cannot independently confirm identity.
3. In the first 150 ms, group consecutive radii ≥1.45 times the recovered
   scale. [Rebound8](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_rebound8.py#L34-L95)
   clears history there. Its state can also clear for other reasons.
   This audit screens that size condition and reports any logged
   `stroke8.phases` separately. It does not replay the phase machine.
4. Check every completed poll from the first large detection to the
   second following mark. A direct [flight point](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_measured.py#L109-L131)
   must be under 70 ms old. Check `wrist_relay` for holds, fallback and
   resumption. Unknown evidence, a timing gap, an uncompleted read or an
   intervening hold prevents a positive report. This measures availability.
   A motor write and an optical recovery are distinct events.
5. Inspect the first two following side detections with normal size, fresh
   processed observations and face marks. Require a first gap below 3.8
   radii, absolute upward movement above .40 radii and a gap increase above
   .35 to over 2.2. Require image continuity, distinct wrist stamps, side
   and wrist ages at most 65 ms, skew below 35 ms, and wrist image rise
   over 10 apparent radii/s. Never advance an earlier timestamp with later
   evidence. The report includes a separate prior approach check and the
   slopes across the interruption and from the last enlarged mark.

## Challenges on earlier simulations

Use the ordinary [CL1813](../cl1813_repeat_land/README.md) and
[CL1824](../cl1824_time_play/README.md) images and clocks. The numeric
exports preserve detector centers, simulated poll times and wrist stamps.
Synthetic fields include the desk point geometry, completed polls, processing
completion set to the image stamp, and a relay history without holds except
where explicitly challenged. These simplified fields test the reader.
They cannot validate physical exposure, processing delay or motor behavior.

Of 68 offers, 67 activated and 18 had an early large detection. The
unactivated offer and four additional holds were excluded. Give the next
frame a large radius of 1.55 times the original held scale without changing
its center or the main flight points. Only the phase comparison moves one
observation later. Scores count the same 18 offers in every row.

| Condition | Side rise | Both views and continuity | Also prior approach |
| --- | ---: | ---: | ---: |
| Original single size loss | 4 | 4 | 4 |
| Additional size loss | 15 | 13 | 13 |
| Missing wrist at confirmation | 15 | 0 | 0 |
| Repeated wrist at confirmation | 15 | 0 | 0 |
| Hold at first following point | 15 | 0 | 0 |
| Every other later side observation removed | 16 | 12 | 11 |
| Registered side image rotated 8° | 15 | 13 | 13 |

Shifting the comparison later added 11 flags and displaced two. Slower
sampling displaced four of the 13 and added three. At ordinary cadence,
seven of 13 first exposures straddled first contact and six followed it.
All 13 confirming exposures followed contact. The read came a median
150 ms before the next simulated contact and in five cases after a rough
apex estimate. With slower sampling the median fell to 118 ms and nine of
12 confirmations were already past the estimate. That estimate adds
outgoing vertical speed divided by 9.81 to the first simulated contact time.
All contact grading happened after the reader ran.

Shift one or both post-loss centers by a held radius horizontally or
vertically in both directions. Recompute corresponding heights while
leaving wrist evidence unchanged. The reader reported a possible rise
on 47/72 first-center changes, 43/72 following-center changes and 44/72
joint changes. These are coordinate substitutions, without re-rendering.
They expose a failure of identity checks even when timing looks good.

### Independent check of the earlier long slope

On [CL1835](../cl1835_descent_span/README.md)'s separate 16 events,
rebuild the simulated scale from five held sightings and recover both side
slopes from their original centers. All 16 long slopes indicated descent.
Three adjacent slopes pointed upward. The final two wrist stamps differed
on all 16, with upward motion in six, including two of the three conflicts.
On three events the earlier wrist stamp was itself a repeat, including
the remaining conflict on 182404. Seven confirming exposures were wholly
past initial contact. Ten anchors were over 120 ms old at the current
poll. The original rule tested the prior poll. This describes the simulation
and offers no reason to alter any physical timeout.

## Reproduce

[Portable code](../../scripts/continual/ready_phase_audit.py) ·
[Validation](../../scripts/continual/ready_phase_audit_score.py) ·
[Tests](../../tests/test_ready_phase_audit.py) · [Costs](cost.json) ·
[Checksums](files.sha256)

From the repository root with Python 3.12, pytest and the pinned Git object
available, run the following checks. The two scorer commands verify the
saved measurements and ZIP without rewriting them. For regeneration in a
separate copy with those two files absent, append `--record` to both.
The portable script itself has no Git or pytest dependency.

```sh
sha256sum --quiet --check artifacts/cl1836_ready_phase_audit/files.sha256
.venv/bin/python -m scripts.continual.ready_phase_audit_score
.venv/bin/python -m scripts.continual.ready_phase_audit_score --bundle
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_ready_phase_audit.py
```

All 25 tests passed. Final commands used 3.87 single-core CPU seconds,
including archive creation, repeat verification, isolated example runs
and tests. Excludes exploration and historical generation. No launch,
hardware, player, qualification or safety changes.
