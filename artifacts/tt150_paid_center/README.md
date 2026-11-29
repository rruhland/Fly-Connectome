# TT150: consistent-plane audit and one-reward central transfer

The apparent rare low-central payment is a lane-accounting artifact. In one
frozen ordinary corpus, the old metric reports 3/284 low-central returns; using
both coordinates at the same projected deep plane reports **0/256**. All three
old positives were physically replayed and were genuinely low **wing** returns.
The three nearest distinct central payments were physically just above 1 m.

The nearest central donor was nevertheless worth a small causal transfer test.
Adding its four ordinarily credited snippets to the actual pre-donor memory
scored **0/3 versus unchanged memory 0/3** on three genuinely new, physically
measured lower central arrivals. All cold/warm commands and referee events were
identical; the added snippets were never nominated. This route stops here.

## One corpus, two accounting rules

`corpus-expanded.protocol.json` pins 976 completed ordinary centered games,
6,546 incoming receipts, and 6,162 distinct exact far-contact/table-bounce
fingerprints. These include ordinary live learning, frozen assessments and the
ordinary follow-on course after TT143's teacher was removed. They exclude actual
teacher action search, changed fixtures, and incomplete courses. Repeated
incoming fingerprints retain both successful and failed continuations.

The old category uses lateral position observed at y=-1.10 m together with a
vertical projection to y=-1.53 m. The consistent category projects **both** x,z
to y=-1.53 m. With upstream p=(x,y,z), v=(vx,vy,vz), vy<0:

```
dt = (-1.53-y)/(0.98*vy)
deep_x = x + (vx/vy)*(-1.53-y)
deep_z = z + vz*dt - 4.905*dt**2
central: abs(x) < 0.10; low: z < 1.00
```

These broad counts are projection diagnostics, not native measurements of all
6,546 trajectories. The inventory also retains an undamped lateral projection.

| Category | Old returned / opportunities | Consistent projected returned / opportunities |
|---|---:|---:|
| Central, low | 3 / 284 | 0 / 256 |
| Wing, low | 208 / 538 | 211 / 566 |
| Central, other | 1956 / 2208 | 1610 / 1848 |
| Wing, other | 3443 / 3516 | 3789 / 3876 |

The requested reverse audit found **zero** paid old wing-low receipts that
became central-low under the consistent projection. The initial 928-game
manifest/inventory are retained as history; the completed 48-game ordinary
TT143 course was added in the separately frozen expanded manifest.

## Actual plane and face verification

`native-audit-fixed.json` replays all three old low-central payments and the
three lowest distinct projected-central payments. Archived actuator commands,
native referee prefixes and original RGB search samples reproduce exactly.
Actual incoming x,z below use physics-step interpolation through y=-1.53 m
before the own paddle, not the projection above.

The paddle is a cylinder of radius **76 mm**, half-thickness 6 mm, face normal
along local z. Alignment is the force-weighted contact normal dotted with that
face normal. Margin is 76 mm minus the force-weighted contact radius; it is not
the ball center's distance from the edge.

| Release / incoming leg | Actual deep x (m) | Actual deep z (m) | Face alignment | Radius (mm) | Margin (mm) |
|---|---:|---:|---:|---:|---:|
| 8761 / 5, TT143 apparent low center | -.117313 | .976284 | -.96536 | 74.742 | 1.258 |
| 9508 / 3, TT80 apparent low center | +.143311 | .988032 | -.95887 | 74.508 | 1.492 |
| 5222 / 0, TT80 apparent low center | +.194775 | .993231 | -1.00000 | 66.702 | 9.298 |
| 8737 / 0, nearest central donor | +.055907 | **1.001050** | -.99956 | 71.219 | **4.781** |
| 13176 / 3, next central | -.070010 | 1.001193 | -.99638 | 74.262 | 1.738 |
| 3451 / 2, next central | -.023150 | 1.001815 | -.98781 | 75.058 | .942 |

All six paid genuine official returns. This establishes the three old claims
as wings and the measured near-central donors as near-threshold successes; it
does not establish that every possible central trajectory below 1 m is
unreachable. `public-donors-fixed.npz` separately contains only causal ordinary
camera PV, own encoders, issued references and actions. The policy never reads
the native ball/face audit or a lane label.

The first recorder failed after 639 actual commands because a NumPy boolean
was not JSON serializable. Its exact source, log and public samples are retained
with `recorder-failure.json`. The same paid prefix was subsequently replayed
and charged again. Its original CPU/wall clocks are unavailable.

## Frozen single-reward transfer falsifier

`transfer.protocol.json` was sealed before scouting/acting. The donor is the
ordinary first return of release 8737 at TT111 practice index 168, from the
normal ready state. Its one actual scalar legal-return reward credited four
snippets with the existing `Credited.keep` rule. Reconstructing that credit
from the public camera/encoder/reference tape reproduces the four actually
saved rows with **zero error**. The second reward from that game is excluded.

Cold is the actual pre-donor 768-row memory. Warm appends just these four rows
and evicts the oldest four under the ordinary capacity rule. Both resume the
same serial boundary; optics, motor field, nomination, forward physics,
elastic controller and search budget 28 remain ordinary. Tests freeze memory
to isolate the practice update. This is a normal reward-gated memory update,
not backpropagation, a forced teacher action or a deployment shot classifier.

The 24 candidate seed streams were fixed first, using training-disjoint launch
recordings and new seeds. A declared requested-target prefilter reduced scout
cost; actual selection used only evaluator geometry, never return success.
Neutral normal-ready physical scouts select the first three distinct actual
incoming crossings with abs(x)<.08 m and z in [.990,1.000) at y=-1.53 m, an
official incoming table bounce and a fixed five-coordinate diversity rule.
Twenty-three scouts were needed. All are retained, including misses and
rejected geometry. This is a curated conditional falsifier, **not a broad
random-game qualification**.

| New seed-stream release | Actual deep x (m) | Actual deep z (m) | Cold / warm legal returns | Actual contact |
|---|---:|---:|---:|---|
| 8761 | +.002986 | .994104 | 0 / 0 | Rim, alignment +.24970, radius 75.611 mm |
| 8056 | +.007341 | .997844 | 0 / 0 | Negative face, initial alignment -1, radius 61.392 mm; still missed |
| 7932 | -.056071 | .994562 | 0 / 0 | Rim, initial alignment -.40891, radius 73.771 mm |

These are new actual incoming seed streams, not the old receipt with the same
release number. `newness.json` checks no candidate stream equals any stream
in the fixed corpus; the measured launch IDs are disjoint from donor training.
Cold/warm order alternates. Each arm starts the ordinary full arena at normal
ready, captures ordinary 30 Hz RGB, acts at 60 Hz and runs until the first own
return or natural miss. All six far-contact, near-bounce and upstream receive
line records exactly match their selected neutral scout after serialization.
Every paired command and every referee event is identical. The new reward's
snippets were nominated **0 times in all 24 nomination calls**.

The historical `transfer.json` falsely records incoming equality as false:
the recorder compared live tuple-valued native events to JSON-decoded lists.
`tt150_report.py` recomputes exact equality on saved JSON fields and writes the
separate `summary.json`; no original receipt, selection or result is changed.
The failure conclusion is unchanged. With no added candidate or action
authority, no radius, duration, extra-lesson or guard sweep was pursued.

## Charged work and reproduction

| Stage | Actual 60 Hz commands | CPU seconds | Wall seconds |
|---|---:|---:|---:|
| Failed initial recorder | 639 | unavailable | unavailable |
| Six exact paid-prefix audits | 2051 | 34.300 | 76.564 |
| 23 neutral physical scouts | 1957 | 9.345 | 26.513 |
| Six first-opportunity test arms | 688 | 19.905 | 46.053 |
| Total | **5335** | **63.550 + unknown failed-recorder cost** | **149.129 + unknown failed-recorder cost** |

Stage clocks exclude Python import startup. Public-camera reconstruction,
corpus inventory and final report take zero actual plant steps. One native
worker was used; no extra full-game qualification was run after the falsifier.
All physical audit and transfer sources remain frozen under their recorded
hashes. The source receipts include an existing TT80 ordinary live archive.
Two byte-identical historical aliases can be restored from tracked receipts:

```
OPENBLAS_NUM_THREADS=1 /workspace/Fly-Connectome/.venv/bin/python \
  -m scripts.experimental.tt150_report --restore-aliases
```

This performs only source/hash, four-row-update, incoming equality, frozen
memory, outcome and cost audits. Historical native commands are in the modules
`tt150_native_audit` and `tt150_lesson_transfer`; they refuse to overwrite their
existing sealed results. The report is reproducible without rerunning physics.

The useful finding is narrower than a new skill: rare ordinary central rewards
sit immediately above the low threshold, several have little rim margin, and
their existing credit/retrieval path does not acquire authority on these three
new lower central balls. A future central-skill claim needs an actual lower
central paid example and changed successful commands on new arrivals.
