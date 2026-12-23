# Desk 36 · Wait for visible separation on ambiguous drops

**Offline only.** Ready has a stronger check for a hand carrying the ball
down, with one opportunity to recover a real release. This reduced false
starts on rendered hand motion. Across 360 matched simulated drops it made
little difference to repeat bouncing. Release from still. Lowering the ball
quickly can still start a stroke.

## Change

[Desk 33](../desk33/README.md) immediately discarded the hold if the image
above the ball followed its first downward movement. Some rendered drops
with a hand following the ball for 19 mm looked exactly like this.

[Detach](../../../scripts/continual/bounce_detach.py) runs only after the
normal steady hold and descent tests. The registered grayscale strip above
the ball is compared at its old position and in a position translated with
the descending ball. A moving match of at least 0.80 beating the stationary
match by at least 0.035 with contrast of at least 2.5 gray levels now
withholds the cue. The previous margins were 0.065 and six gray levels.
A missing or uninformative initial strip can still let a hand movement
through. This detector cannot certify that the hand is clear.

On a challenge, preserve the optical lock for the next table observation
without authorizing a stroke. Within 15–80 ms, require another centered
descent above the stable blade, apparent speed between 0.60 and 2.8 m/s,
a new corroborating wrist sighting within 50 ms of that table frame and
a strong match at the stationary location of the *challenged* strip.
That match must reach 0.88, beat the moving one by at least 0.16 and
have contrast of at least six gray levels. Failure requires a new hold.
The position and height come from the later table mark. There is no
retrospective motor command. Missing pixels on the recheck cannot give
a positive result. No additional setup, motor profile changes, learning
labels or backpropagation were introduced.

Ready records scalar comparisons under `onset.context` and
`onset.separation`, or at the top level of the idle diagnostic. Replay
checks timestamps, displacement and wrist availability, then recomputes
the decision. Logs with only context still use Carry. All four earlier
active physical attempts replayed with 40, 136, 24 and 51 verified
exchanges. Those traces lack the image evidence for this test. No
live USB device was used and no new physical bounce is claimed.

## Hand tests

[Matched images](../../../scripts/bouncing/carry_audit.py) use 20 or 30 Hz,
synthetic wrist marks, jitter, exposure changes and blur. Half the draws
use four grip cutouts from local stills and half use generated fingers.
The three fast additional controls translate the entire grip with the
ball at 0.55 m/s, brake after 60 mm in 90 ms, or accelerate through
110 mm in 170 ms. Each seed is reused across motions, so these are
paired cases with correlated outcomes. Some exploratory versions also
accepted abruptly braking hands. This motivated the stronger second
comparison and fresh wrist requirement.

| Motion | Trials | Carry starts | Detach starts |
|---|---:|---:|---:|
| Steady hold, tremor, slow lowering | 240 | 0 | 0 |
| Six quick lowerings, 120 each | 720 | 232 | 179 |
| Additional dash, plunge and lurch | 240 | 73 | 50 |
| Drop with hand stationary | 200 | 199 | 199 |
| Withdraw hand | 120 | 118 | 118 |
| Follow briefly then separate | 200 | 162 | 183 |
| No hand | 120 | 120 | 120 |

For the 200 following drops, 26 newly detected releases came at the
cost of five previously detected ones. No quick lowering newly triggered
in these draws. **229 of 960** quick lowerings still triggered through
the initial detector. Actual moving hands can have quite different
texture, acceleration, deformation, occlusion and lighting.

## End-to-end fake bus

Only the departure rule changes between the two online CL694 controllers.
Both use the [Desk 35](../desk35/README.md) pitch recovery. Each trial
counts, including missed releases. Assisted hits require upward speed
above 10 mm/s and a subsequent rise of at least 45 mm. Repeats and triples
require at least two or three assisted hits and a settled return.
The scorer alone sees the simulated contact and outcome.

| Attempts | Release cues, old → new | First paddle moving up | Repeats | Triples |
|---|---:|---:|---:|---:|
| Standard, 120 | 108 → 111 | 79 → 81 | 59 → 60 | 10 → 11 |
| Synthetic clocks, 72 | 64 → 64 | 41 → 41 | 27 → 27 | 10 → 10 |
| Camera turn and room clutter, 72 | 50 → 50 | 37 → 37 | 22 → 22 | 4 → 4 |
| Height and latency variation, 96 | 82 → 82 | 60 → 60 | 31 → 30 | 11 → 11 |

The 360 attempts gained four release cues and displaced one. Settled
returns went from 296 to 299. Both scored 64 repeats in the first two
attempts per condition and 139 overall. On changed plants, repeats went
from 74 to 75. At 20 Hz the newer detector triggered on 107/135 and
scored 40 repeats. At 30 Hz it triggered on 200/225 and scored 99.
Plant mixes differ by frame rate. On two of the four recovered drops the
paddle was stationary at first contact. A cue at 207 ms left just 16 ms
before contact on one varied drop.

On the 72 synthetic-clock attempts, the old and new online controllers
each scored 27 repeats, frozen CL694 scored 28 and restarting the inverse
and response bank each drop scored 29. Cold, reset and passive hold each
scored zero. On changed plants the first four each scored 15. There is
evidence for the acquired motor here, with no repeat advantage from
continued learning. The single extra triple across the wider panel came
from one condition.

The standard, camera-turn and varied panels replay host frame timing from
local logs. Only the camera-turn panel composites over a local still.
That still already includes the arm, a paddle and ball, so a second
rendered paddle and ball are a clutter stress test. These are generated
drops. Both arms pay the same existing 0.8 ms context processing allowance.
The simulation does not separately charge extra comparison time. A local
single-threaded microbenchmark of one strip extraction plus one comparison
on a 640 × 480 grayscale array took 0.24 ms median and 0.29 ms p95 over
2,000 calls, excluding capture, tracking and bus time.

## Reproduction

Use the project Python environment. The first command uses self-contained
images. For the local patch half use `--first 176600 --folder runs/visibility/held`.
For the additional 40 draws per grip source use seeds 174800 (local)
and 174900 (generated) with cases `slow hold tremor dash plunge lurch fall follow`.

```powershell
python -m scripts.bouncing.carry_audit fast ease lurch dash brake plunge fall open follow alone --detach --first 176700 --count 60
python -m scripts.bouncing.detach_score check --synthetic --reverse --first 175000 --count 3 --fps 20 --out runs/desk/check20.json
python -m scripts.bouncing.unwind_audit runs/desk/check20.json
```

For each panel run four times. Add 0, 100, 200, 300 to the starting
seed, respectively, with 20, 20, 30, 30 Hz. Add `--transfer` to the
second and fourth calls. Pass the resulting paths together to
`unwind_audit` for pooled counts.

| Mode | Start | Count | Other options |
|---|---:|---:|---|
| check | 175000 | 3 | `--synthetic --reverse` |
| turn | 175400 | 3 | `--reverse --background` with the eighth sorted local held still |
| pair | 175800 | 5 | defaults |
| varied | 176200 | 4 | `--reverse` |

Private stills and timing logs remain local. Use `--synthetic` and omit
the background for an independent run without those files.
