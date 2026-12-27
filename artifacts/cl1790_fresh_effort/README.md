# CL1790 · Early preparation improved total returns. Retained timing left play unchanged.

**The median was five and all 24 first playable offers were returned by every arm.** Both timing players earned 144 legal returns vs 130 ordinary. The updating player changed its demand estimate 139 times relative to fixed timing. It never changed the move-or-wait decision. Keep the ordinary player. This replication fails its median, retained-learning and movement criteria.

[Game verification](witness/README.md) · [Fresh allocation](../tt2433_cl1790_roster/allocation.json) · [Launch verification](launches.json) · [Learning audit](../../scripts/continual/fresh_effort_score.py) · [Launch checker](../../scripts/continual/fresh_effort_launches.py)

## Active development panel

Each role began with empty optical history and carried its own observations, gain and updates through 24 complete native games in allocation order. All used the CL908 five-joint stroke memory, the assisted tracker, cue and recovery, stock physics and TT2260 physical opponent. Timing means predicting required pan and roll motion from the earliest usable incoming packet and beginning a learned approach on high demand. Fixed starts with 159 CL909 labels. Updating adds a label at each eligible later cue. Both retain the same motion readout and threshold. The actor never calls a search teacher. Allocation checked 2,954 manifests and donor histories. These are fresh development launches in a familiar simulation family. No qualification or hardware.

| Player | Returns in successive groups of six starts | Total | Median | Maximum | Immediate failures | Later contacts / offers |
|---|---|---:|---:|---:|---:|---:|
| Original | 24, 47, 26, 33 | 130 | 5 | 15 | 0 | 118 / 130 |
| Fixed timing | 24, 65, 23, 32 | 144 | 5 | 18 | 0 | 131 / 144 |
| Continually updated timing | 24, 65, 23, 32 | 144 | 5 | 18 | 0 | 131 / 144 |

The opponent supplied a legal reply to every legal arm return, with zero fallback placements. Per player, four opening attempts on three starts produced no playable ball. Replacement serves added zero. A continuation release ID recurred but supplied a playable ball only once. There were 24 distinct playable opening IDs per role. The updating arm faced incoming lateral positions from −.259 to +.331 m, bounce depths .309–1.299 m, pace 2.28–5.25 m/s and spin magnitude 2.15–53.77. 97 of 144 later offers met the existing multiple-change criterion. No conclusion about the entire reachable area.

## What changed

Of 143 usable timing decisions, both moved early on 11. Both identified 10 of 25 true high-demand estimates and had one false alarm. The labels measure what the waiting motor would request. They do not predict the value of intervening. Absolute demand-magnitude error was 8.21 vs 8.14 mrad per cycle updating vs fixed. One later shot had no eligible timing packet. The optical revision modified 13 requests per role. All updates were checked against accumulating earlier measurements, each command reissued from public observations and every launch reconstructed independently. The separate court replay verified 37 distinct physical trajectories covering all 72 histories. See the preserved correction for the first reviewer's treatment of optical counts.

Against ordinary, three starts lengthened, four shortened and the net gain remained four after removing the largest pair. On seven starts the first command difference was early preparation. One immediately saved the matched shot on the third serve of zero-based start 17. Six other first differences came four ticks after a common cue through different accumulated optical gains. Those starts netted zero despite gains of nine and losses of seven and two. Later rally differences reflect changed physical histories.

| Measured motion | Original | Each timing player |
|---|---:|---:|
| Rapid turns/s | 3.46413 | 3.46451 |
| Absolute RMS jerk, rad/s³ | 1,057 | 1,072 |
| Jerk/speed, s⁻² | 1,012 | 1,005 |
| RMS jerk on 13 matched changed approaches, rad/s³ | 855 | 729 |

The local improvement did not extend to the complete trajectory. The shell collecting the three workers returned a nonzero status after all 72 game files appeared. All logs reached their final launch. The checks below passed on those exact files. Recorded game CPU 1,193.98 s, scoring and launch checks 8.09 s, independent witness and its test invocations 602.20 s. No change to the standard player.

[Protocol](PROTOCOL.md) · [Results](results.json) · [Code](../../scripts/continual/fresh_effort.py) · [Tests](../../tests/test_fresh_effort.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
# For a new allocation use the original inventory at 8f15af93d.
# Otherwise keep the committed allocation, sources and lock and skip allocate.
.venv/bin/python -m scripts.continual.fresh_effort allocate
for role in update original fixed
do
  taskset -c 0 .venv/bin/python -m scripts.continual.fresh_effort "$role"
done
.venv/bin/python -m scripts.continual.fresh_effort_score
.venv/bin/python -m scripts.continual.fresh_effort_launches
# Follow witness/README.md for the separate court.
.venv/bin/python -m pytest -q tests/test_fresh_effort.py
```
