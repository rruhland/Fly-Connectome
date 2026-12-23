# Desk 09 · Time between a camera read and a usable mark

Local Ready now takes the latest BGR image directly from each camera.
Previously capture ran the browser detector, encoded a JPEG and converted
it to base64. Ready decoded it and ran its own detector on the same image.
The direct path retains rotation, shadow lift, automatic exposure fallback,
the orange tracker, red blade fit and background registration. Preview
overlays use a copy. The shared browser path retains its detector and wire
format. No new input reaches the motor policy.

## Replay of archived camera images

The [benchmark](../../../scripts/bouncing/latency_score.py) uses 11 private
held RGB pairs including three very dark pairs. Each view gets a fresh
tracker and three successive evaluations of the same still, with registration
on the table. After warmup, five alternating passes give 165 timings per
view and path. With one OpenCV thread as in the desktop app, median and
95th percentile wall times in milliseconds were

| View | Previous processing | Direct |
|---|---:|---:|
| Table | 26.44 / 33.83 | 9.05 / 14.05 |
| Wrist | 16.36 / 20.72 | 1.08 / 2.09 |

This times computation on saved pixels. It excludes sensor exposure, USB,
rotation, scheduling, network transport, display and the wait for a motor
cycle. It cannot establish live camera FPS or motor latency. During practice
the table caption and saved timings measure from read completion to
registration, including any wait between camera and detector threads.

Both paths saw a ball in the same 21 of 22 images. Center differences
were at most 0.62 px. The old path found 11 blades and direct found 10,
with shared centers within 0.94 px. On the missed image the red contour
reached row 479 before JPEG compression. Keep rejecting boundary contours
when acquiring a reference. These are agreement checks without truth labels.

## Rendered release tests

The [pixel test](../../../scripts/bouncing/desk_pixels.py) renders 12
drops and 12 held controls in each of fast, automatic, dim and changing
light. It varies integration blur and camera phase at 20 and 30 fps.
Both paths acquired 48 blades in the drops and detected 48 releases,
with zero premature or held triggers. Of 238 falling frames, 234 after
JPEG and 233 direct gave centers within half a radius. All misses were
in changing light. The wrist was assumed visible. This isolates table
image processing and does not establish live detection under occlusion.

## Matched timing tests

Use the [Desk 08](../desk08/README.md) world, physical log offsets, finite
paddle, movement limits, simulated encoders and actual return loop on a
fake bus. Keep the same exposure lag, independent view phases, noisy
marks and losses. Only delay access to each mark until its simulated
processing budget has elapsed. Capture times stay unchanged. No contacts,
future observations or simulator states enter the learner. These tests
use noisy marks, separate from the rendered pixel experiment.

The initial replay with default OpenCV threading gave medians of 27.75
and 17.44 ms previously, 8.93 and 0.82 ms direct. Fix the two view costs at
28/17 and 9/1 ms respectively. Start two independent panels from table
memory. Each has 12 profiles with four drops each. The second changes
drives, mounting, leverage and available travel. Retain each online
inverse across profiles. All controls use direct timing except the first
row. Frozen and fresh refer to the inverse, with the same pitch response
adjustment between drops. Fresh restarts the inverse from table memory
each drop. Cold starts without that prior.

| Controller | Up at first hit | Assisted 12–20 cm rises | Repeats with return | On changed panel | First two after switches | Settled returns |
|---|---:|---:|---:|---:|---:|---:|
| Previous timing, online | 22 | 18 | 12 | 8 | 10 | 92 |
| Direct, online | 42 | 33 | 17 | 8 | 12 | 92 |
| Fresh | 35 | 24 | 15 | 9 | 10 | 92 |
| Frozen | 35 | 24 | 15 | 9 | 10 | 92 |
| Cold | 1 | 1 | 1 | 1 | 1 | 91 |
| Original CL694 reset | 2 | 2 | 1 | 1 | 1 | 68 |
| Passive | 0 | 0 | 0 | 0 | 0 | 92 |

All roles detected 94 of 96 drops with no early triggers. Up requires
more than 10 mm/s of upward blade speed. A repeat requires two active
rises of at least 45 mm with that speed. Return requires arrival and
settling within 1.5° of home on all axes. The rise column counts events.
The changed panel and first two after switches are subsets of the repeats
with return, out of 48 and 44 drops respectively.

The first request exceeding 0.15° from home preceded impact on 91 drops
versus 86 previously. Among drops with both request and hit, median lead
grew from 65.5 to 84 ms. Direct gained nine repeat-and-return cases and
lost four against previous timing. Against frozen it gained five and
lost three, with a net loss of one on the changed panel. Earlier
processing helps first-contact timing more consistently than repetition.

* With the local saved inverse at 2,635 updates, first upward hits rose
  from 30 to 42. Repeats with return rose from 14 to 15, gaining eight
  and losing seven. This private checkpoint was read only.
* With sustained 95th percentile costs of 34/21 vs 14/2 ms, table start
  gave 16 vs 41 upward first hits and 11 vs 17 repeats with return
  (ten gained, four lost). This is a fixed stress case, without jitter.
* Neither wrist-only profile produced an upward first hit with the new
  median timing. The physical lift delay and load response remain open.
  No hardware was accessed and no physical bounce was verified.

## Reproduction

Run from the project root with the offline Sandbox fixture available.
The first command needs local private images. The others generate their
own inputs. Add `--tail` to each drops command for the slow processing
comparison and choose a different output file.

```powershell
python -m scripts.bouncing.latency_score held --out runs/desk/held09.json
python -m scripts.bouncing.latency_score pixels --first 97400 --count 12 --out runs/desk/pixels09.json
python -m scripts.bouncing.latency_score drops --out runs/desk/timing97200.json
python -m scripts.bouncing.latency_score drops --first 97300 --transfer --out runs/desk/timing97300.json
```
