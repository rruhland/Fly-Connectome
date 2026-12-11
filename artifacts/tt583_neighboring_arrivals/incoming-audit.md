# Independent TT583 incoming-family audit

The saved intake passes the recorded physics and input checks, with **zero
new physical runs**. All 48 assigned flights settled: 44 delivered a scorable
incoming ball, and four remained unoffered. The four actual signed actions on
each valid incoming give 176 matched trials.

There are twelve distinct source-game parents, but only **nine** vary a ball
following a previously earned near stroke. Families 11885, 5392 and 9264 target
leg zero and instead vary the first response to the original measured opening
feed. Those three are reported separately rather than called earned-stroke
families. Carry roots are attributed to the actual first source-game card:
10433 belongs to parent 10089; the separately held 5119 belongs to parent 3193.
All twelve family parents, twenty-four unrelated-practice parents and eight
held unrelated parents are distinct across and within these groups. Actual
opening-shot fingerprints also do not overlap between groups.

For all **36** variants of the nine later-receive families:

- The preceding near contact, its actual separation and its official legal
  far-table award are exactly equal to the original recorded stroke.
- The earlier physical event prefix and signed commands through separation
  are exact. Near commands through the subsequent official award also match.
- The new request is already drawn before that award. The intake correctly
  varies the real request at its normal timing; it does not install a later
  ball state or force a contact after the award.

All 48 actual designated requests match their preassigned target vectors.
All 44 valid physical deliveries carry that target. Across the saved flights
and action branches, 173 observed non-designated request slots retain one
unchanged target per family/leg. For each valid incoming, all four actions
share the **entire** recorded optical/body/reference/previous-encoder cut,
the signed prefix, and independently recomputed incoming contact/separation/
legal-bounce identity. The first public sample matches the cut; zero reproduces
the corresponding recorded flight's actual control suffix. Every valid
variant produces a physically different incoming from its original center.

## What “neighbor” means in these receipts

Requests are selected near an intended lateral displacement, with small
additional changes in the other target components. Median absolute requested
changes are 51.6 mm lateral, 5.65 mm depth, 4.59 mm height and .035 m/s pace.
These are requests to the physical opponent, not imposed ball coordinates.

At the same actual reception plane **y = −1.1 m**, the median position change
from the center is **54.8 mm** (maximum 94.9 mm). Median velocity-vector change
is **.199 m/s**, but the maximum is **1.051 m/s**. Thus these are useful real
local arrivals, with some substantially different velocities; they are not
pure lateral finite differences or identical balls shifted by a constant.

All **11/11** valid `test_inner` arrivals lie within their own family's training
lateral interval. Only **1/11** valid `test_outer` arrivals does. The two splits
therefore predominantly distinguish actual lateral interpolation and
extrapolation, not just nominal request names. This interval check is lateral
only and does not establish multivariate interpolation in velocity/body state.

## Invalid feeds and the learning denominator

5392 `fit_right` and `test_inner`, and 5984 `fit_left` and `test_outer`, are
unoffered. Their markers agree with the actual flight, request and terminal;
none has fabricated motor trials. Both preceding earned strokes on 5984
remain paid. No unoffered variant is converted into a pupil failure or replaced.

Additional training assigns 24 neighbor attempts but obtains **22** valid
contexts; with twelve centers this is 34 rows, versus 36 for the twenty-four
valid unrelated-practice contexts plus centers. The comparison is equal in
assigned additional contexts, not identical earned-label or CPU budget. Held
neighbor evaluation has 24 assigned and 22 scorable arrivals. Whole-parent
transfer is the separate eight unrelated historical cuts, not these same-parent
held offsets. Neither set is a newly enrolled autonomous full-game population.

The realized intake supports training and a physically meaningful test of
local correction robustness. Use the actual public cue/body state and keep
paired gains and harms; do not infer a universal lateral-response derivative
from intended offsets. This audit establishes saved causal invariants, not a
successful policy, retained older skills or an independent native replay.

Reproduce without a renderer, simulator or policy import:

```sh
/workspace/Fly-Connectome/.venv/bin/python -m scripts.experimental.tt583_incoming_audit --require-complete
```

The verifier is `scripts/experimental/tt583_incoming_audit.py`.
`incoming-audit.json` records all checks, exact source hashes, realized vectors,
invalid statuses and parent identities; `incoming-audit.log` is the compact
summary. A partial run reports pending receipts; final mode rejects incomplete
or mismatched evidence.
