# CL2016 · Keep the lift through a deep swing

**Try the sustained correction in simulated development games.** It
cleared all 13 previously intersecting drives locally. It kept every
recorded award and every stable local return. Command jerk fell on all
four comparisons against [CL2010](../cl2010_rival_floor/README.md).
The smallest sampled clearance was 1.49 mm. This correction was revised
after seeing the first transfer failure. Its effect on a full game,
subsequent play and safety remains unknown.

## What changed

On CL1987 game 19 drive 12 the previous correction reversed its elbow
request several times. The drive explained 55% of the increase in
squared second differences of issued rates. On game 17 drive 14, the
measured paddle stayed well above the low reference. Lifting throughout
that lag displaced an award.

The [movement](../../scripts/continual/rival_cushion.py) waits for
the same public warning, then averages the current lift and the two
previous lifts with weights .4, .4, .2. The five alternatives share
the original optical arm, camera inputs, measured joint change and
direct requests. No backpropagation, simulator state or future command
enters the controller. The warning time in the records is the first
CL2010 intervention. The actual response can come later.

| Development on 12 drives | Clear awards | Stable clear awards¹ | Issued jerk per speed |
|---|---:|---:|---:|
| Average the lift | 11 | 11 | 847 |
| Also anticipate descent | 12 | 11 | 848 |
| Reduce support for a lagging blade | 12 | 12 | 852 |
| Also release slowly | 11 | 10 | 854 |
| Reduce both descent and reference support under lag | 12 | 12 | 850 |

¹ A stable award requires all three flights to score and the nominal
arm to clear. The signed geometry check covers only the nominal flight.

The [frozen fifth choice](selection.json), `soft`, retained every
recorded award on the three other archives. It still intersected by
0.43 mm on CL2000 next game 5 drive 7, after contact. A strong lift
increased the gap between the requested blade and actual arm, causing
support to relax too soon. The [single follow-up](SUSTAIN.md) removes
the lag discount once the internal lift reaches 24 mm. It changed seven
of 56 graded drives and increased that margin to 9.13 mm. No new
nominal or stable changes from this revision.

## What counted

The following table compares the original uncorrected arm, CL2010
`rim`, and the revised `sustain` movement on the same drives. Bypasses
are separate, with original awards over untouched drives. The recorded
column is original full-game credit for the graded drives. The local
referee stopped three previously credited shots early due to overlap.
The [CL2010 report](../cl2010_rival_floor/README.md) identifies each.

| Roster | Graded | Bypasses | Recorded | Local awards | Stable awards | Revised minimum |
|---|---:|---:|---:|---:|---:|---:|
| CL1987 settle | 12 | 49/53 | 12 | 11 / 11 / 12 | 11 / 10 / 12 | 1.49 mm |
| CL1993 settle | 4 | 36/44 | 3 | 3 / 3 / 4 | 3 / 3 / 3 | 14.31 mm |
| CL2000 next | 19 | 39/48 | 15 | 14 / 16 / 15 | 12 / 13 / 13 | 4.48 mm |
| CL2000 earlier | 21 | 42/52 | 17 | 16 / 18 / 17 | 16 / 17 / 17 | 3.51 mm |

One additional return on CL1993 game 22 drive 7 missed at +1 mm.
The two extra pressure wins from CL2010 disappeared on next game 10
drive 8 and earlier game 0 drive 11. The earlier game 10 loss at
+1 mm was recovered. These records share starts and some trajectories.
They test acquired movement on recorded requests. No online learning
or median claim follows.

## Five-joint movement

Each triplet follows the same column order as above. Use common drive
durations at 60 Hz, ending at the earliest available termination or the
recorded boundary. Because CL2010 stopped one drive early, these
intervals are slightly shorter than the paired development ranking.
Jerk is divided by RMS speed. [Full counts](summary.json) include
joint turns, normalized issued speeds and pre-contact comparisons.

| Roster | Issued jerk | Measured jerk | Measured RMS rad/s | Rapid issued turns/s | Rapid measured turns/s |
|---|---:|---:|---:|---:|---:|
| CL1987 | 831 / 909 / 849 | 1007 / 951 / 924 | 1.647 / 1.634 / 1.637 | 0 / 1.18 / .20 | 3.55 / 2.37 / 1.78 |
| CL1993 | 631 / 674 / 636 | 1052 / 1084 / 1060 | 1.506 / 1.503 / 1.503 | 0 / 0 / 0 | 1.71 / 1.71 / 1.71 |
| Next | 630 / 761 / 648 | 1001 / 994 / 953 | 1.652 / 1.643 / 1.643 | 0 / 1.98 / .49 | 2.22 / 1.85 / 2.10 |
| Earlier | 835 / 920 / 850 | 1075 / 1002 / 976 | 1.675 / 1.664 / 1.663 | 0 / .56 / .67 | 4.25 / 3.80 / 2.68 |

Issued jerk still exceeded the uncorrected arm. Rapid issued turns
on earlier pressure and rapid measured turns on next pressure also
exceeded CL2010. Recovery motion remains untested.

## Reproduction and scope

Use [rival_cushion_sustain](../../scripts/continual/rival_cushion_sustain.py)
for the revised pressure arm. Load `optical = library(files)` once, then
use `Controller(ordinary, models, optical)` with the existing CL2000
inputs. The [initial pressure hook](../../scripts/continual/rival_cushion_live.py)
retains the first frozen movement. Each passed reissue on both pressure
transcripts, 45,436 commands including 1,035 native movement reads.
Peak discrepancy below 4e-13. Twenty-two further reads after local
termination used recorded joints for arithmetic checks only.

[Protocol](PROTOCOL.md) · [Tests](../../tests/test_rival_cushion.py) ·
[Hashes](files.sha256)

The 792 local grades include repeated originals and fixed-command
flight shifts of ±1 mm. Nominal geometry was checked at 480 Hz through
drive end or local termination. Earlier pressure games 4 and 23 each
ended one revised drive early. No shifted geometry or bypass stability
claim. Recorded stages used 183.02 CPU seconds including child processes.
Excluded authoring, tests, and one incomplete reissue launched before
the earlier archive finished.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md)
in a separate checkout with CL2010, both plans and all prior inputs,
but no generated CL2016 outputs.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 2 .venv/bin/python -m scripts.continual.rival_cushion_trial development
taskset -c 2 .venv/bin/python -m scripts.continual.rival_cushion_trial freeze
taskset -c 2 .venv/bin/python -m scripts.continual.rival_cushion_trial settle
taskset -c 2 .venv/bin/python -m scripts.continual.rival_cushion_trial next
taskset -c 2 .venv/bin/python -m scripts.continual.rival_cushion_trial earlier
taskset -c 2 .venv/bin/python -m scripts.continual.rival_cushion_reissue
taskset -c 2 .venv/bin/python -m scripts.continual.rival_cushion_retest
taskset -c 2 .venv/bin/python -m scripts.continual.rival_cushion_score parity
taskset -c 2 .venv/bin/python -m scripts.continual.rival_cushion_score
taskset -c 2 .venv/bin/python -m pytest -q tests/test_rival_cushion.py
```
