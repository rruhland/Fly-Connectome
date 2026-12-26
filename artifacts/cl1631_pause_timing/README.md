# CL1631 · A ball can look stationary after the hand disappears

The last image of the apparent pause already sampled the changed scene in
**48 of 48** ordinary drops, hand withdrawals and hidden carries across
[CL1624](../cl1624_swept_support/PROTOCOL.md) and
[CL1626](../cl1626_pause_match/PROTOCOL.md). The first image in those five-frame
windows had zero such samples. The detector used only available images. A
stationary center alone did not establish a clean reference for the hand.

This is a [retrospective audit](PROTOCOL.md) of two inspected simulation
panels with eight paired setups each, 72 and 88 cases. The CL1626 replay of
162407 is excluded. No new images, learning, movement or permission changes.
The observations cannot establish a physical failure rate or a motor benefit.

## When the reference was acquired

At the first CL1625 motion-only opportunity, subtract the recorded support age
from the side image stamp. Recover the five consecutive marks ending there
and check their median, spread and time span against the stationary lock.
CL1624 fits color on all five images and uses the last image for the original
swept strip. CL1626 compares upper strips against that same last image.
An exposure partly after the event can affect either computation.

| Scene samples after time zero | CL1624, 24 cases | CL1626, 24 cases |
|---|---:|---:|
| Any in last image | 24 | 24 |
| All 11 in last image | 12 | 3 |
| Any in penultimate image | 12 | 6 |
| Any in first image | 0 | 0 |

The three case types above each contribute eight per panel. In hidden carries,
the fingers vanish for every simulated sample after zero. The counts in the
last image by room 0 through 7 were **11, 6, 11, 11, 6, 10, 10, 11** and
**5, 4, 11, 8, 3, 3, 7, 8**. The false [CL1625](../cl1625_release_window/PROTOCOL.md)
signal on 162407 used a reference stamped at 56.02 ms whose last image
sampled 1.93–30.11 ms, entirely after disappearance. The CL1626 bilateral
check accepted hidden carry 162600 with 5/11 samples after disappearance.
These overlaps identify a risk. Their contribution to individual errors
requires a matched change of reference.

For all cases zero means the scene starts changing. The lowered and paused
ball starts down at zero and releases at 480 ms. Near substitution removes
the original at zero and adds a sharp replacement after a 40 ms stamp.
The 30 mm substitution uses an altered trajectory over 64 ms and is scored
as a negative. Ordinary, withdrawing and nudged releases occur at zero.
The deadline uses the original nominal 26 mm plane, including the lower
release height or 0.15 m/s initial downward speed where applicable.

## How much time remained

Time left is the nominal deadline minus the consuming read. A timely cue
occurred at or after release and strictly before that plane. The median and
last two columns use only timely cues. A false cue includes an early signal
before a later release. The two margins describe opportunity without
assuming how quickly the arm could respond.

| Panel and cue | Timely | Late | False | Median ms | ≥1 read interval | ≥50 ms |
|---|---:|---:|---:|---:|---:|---:|
| CL1624 Ready | 16 | 0 | 52 | 69.4 | 16 | 14 |
| CL1625 full | 14 | 0 | 1 | 34.1 | 8 | 4 |
| CL1626 Ready | 24 | 0 | 61 | 64.2 | 19 | 16 |
| CL1626 motion only | 19 | 5 | 35 | 36.8 | 11 | 3 |
| CL1626 bilateral | 13 | 0 | 8 | 30.9 | 6 | 0 |
| CL1626 bilateral with research | 7 | 2 | 5 | 20.1 | 2 | 0 |
| CL1627 learned local | 15 | 3 | 10 | 30.9 | 7 | 1 |
| CL1627 learned local with research | 8 | 3 | 6 | 20.1 | 2 | 0 |

Each panel had eight lowered releases. Ready fired on all at 100–133 ms.
The 80 ms candidate window in image timestamps expired before the actual
release on every one. The historical intersection takes the later of two
first signals. In six CL1626 lowered releases the research guard acquired a
new lock in between. Treating those six pairings as silent changes the raw
Ready/research count from 11 timely, 8 late and 6 false to **8, 5 and 6**.
It removes the only late cue of the [CL1627](../cl1627_release_memory/PROTOCOL.md)
rotated-label intersection on 162602. Bilateral and learned local intersections
are unchanged. These intersections describe co-occurrence only. This sensitivity
check flags a research lock strictly after the earlier read through the later
read. It cannot establish continuing validity of any other cue.

## Camera and clock checks

Both panels use four focal pairs in different orders and with different
rolls. Each room's side and wrist focal lengths, side roll,
gain and sensor settings are recorded in `setups`. The 11 samples use the
original sensor's exposure midpoints. The roll profile has a 40 ms age and
31 ms shutter, the slow profile 60 and 46 ms. Side stamps require another
9 ms before consumption on a 30 Hz read. No measured detector or actuator
latency is included.

CL1626 rooms 4–7 also translate the decoded side image after stamp zero by
up to 3 horizontal and 1.5 vertical pixels. The wrist image stays unchanged.
This can shift an image exposed before the event. Among ordinary, withdrawing
and nudged releases, the first four rooms had 12 timely motion opportunities
and 12 timely bilateral cues. The shifted four had 7 timely motion opportunities,
5 late ones and 1 timely bilateral cue. Other room parameters vary too, so
this comparison cannot isolate the effect of translation.

## Reproduction

The [script](../../scripts/continual/pause_timing.py) checks archived records
against the simulation definitions. [Results](results.json) include per-case
seconds, exposure counts, input SHA-256 hashes and counts in timely, late,
false, silent order. From the repository root the [tests](../../tests/test_pause_timing.py)
recompute the audit in memory and compare all entries except CPU time.

```sh
PYTHONPATH=.:src .venv/bin/python -m pytest -q tests/test_pause_timing.py
```
