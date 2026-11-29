# TT201: encoder-conditioned outbound stopping states did not rescue the next ball

All ten fixed signed joint probes failed on both low development balls. Both routine balls remained legally returned and answered under every probe. The physical reward vector was therefore identical for stock and every candidate: **miss, miss, paid-and-answered, paid-and-answered**. The changed body states affected later native contact, but provided no low return to learn from. The registered stop rule closed this family without fitting weights, opening the four reserved new draws or running whole games.

## Why this action family

[TT121](../tt121_recovery_memory/README.md) found that ordinary post-strike displacement and velocity already dissipate before the next far hit. Simply braking back home earlier has little remaining authority. [TT56](../tt56_postures/README.md) tried fixed and encoder-selected learned receiving hubs with no same-ball conversions, and [TT94](../tt94_optical_rebound/README.md) found that a better mean-reply forecast did not make its preparation reliably helpful. [TT190](../tt190_full_departure_risk/README.md) recommended testing attainable post-strike body states against the same real next delivery.

TT201 tested retaining part of each stroke's *own observed stopping state*, rather than returning to a stored pose or replaying a previous stroke. At a causal outbound cue, let `h` be the ordinary home, `q` the five observed joint encoders, and `v` their finite difference over up to three actual 60 Hz controls. The family computes

```text
d = clip(q + 0.10 v − h, −0.35, +0.35) radians
target = clip(h + w ⊙ d, ordinary joint limits)
```

The ten probes use one coefficient of `w` equal to +0.8 or −0.8, with the other four zero. Every nonzero probe commands this common five-joint endpoint: unretained axes explicitly target home. This can suppress some ordinary raw-field follow-through on those axes; the probes are **signed per-joint retention within a common stopping-endpoint family**, not pure additive one-axis perturbations relative to stock. Each positive/negative pair shares the same endpoint scaffold. The measured off-axis command differences are retained in `summary.json`.

The actor arms after an ordinary observed inbound, then requires two distinct, recent supported stereo fits with outbound speed above 1.15 m/s and observed y between −1.35 and +1.20 m. Fit RMS must be below 2.10, depth uncertainty below 0.141 m and age below 85 ms; successive fits must be less than 55 ms apart. A stopping endpoint is admitted only if five evenly spaced configurations along the current-to-target path pass the existing static geometry check. Every candidate passed that precheck in these four cases.

The first ordinary observed inward velocity below −0.9 m/s releases the hold to stock; a fixed 90-control timeout is an additional bound. The normal optical MPC continues to advance every control throughout the hold. The same mechanism may act again on the following outbound interval while the evaluator waits for the target's physical answer. Original signed command bounds ±0.8, joint bounds, drive dynamics, grip and observations remain unchanged. No requested target, release identity, event flag, native ball/body state or future observation enters the actor. It receives standard 30 Hz exterior stereo, 60 Hz own encoders and issued references. There is no backpropagation.

## Fixed development comparison

The four sources are ordinary continuous physical games from the previously public TT75 original-CARRY frozen control. They were deliberately chosen as two low misses and two routine payments, so these are development cases, not a new held course. Heights below are the established evaluator projection to the deep receiving plane, not hidden actor inputs or exact measured deep-plane heights.

| Release / next leg | Projected height | Source role | Public outbound fork | Stock target | Each of ten probes |
|---|---:|---|---:|---|---|
| 9060 / 1 | 0.9771 m | Low miss | 104 | Miss, no touch | Miss, no touch |
| 12144 / 2 | 0.9883 m | Low miss | 196 | Touch, unpaid | Touch, unpaid |
| 10339 / 1 | 1.0758 m | Routine paid | 102 | Paid and answered | Paid and answered |
| 15541 / 1 | 1.0666 m | Routine paid | 100 | Paid and answered | Paid and answered |

The same CARRY memory is frozen in every branch. Before the fork, the ordinary actor actually executes its controls and takes its normal RGB exposures. Commands and native events must exactly reproduce the historical ordinary prefix. The snapshot copies the complete solver workspace, opponent/referee lifecycle, public observer, ordinary actor/RNG/history, nominal twin and body state. Each branch then observes and acts on its own actual ensuing camera frames. Prefix acquisition is paid once per context; every independent suffix is paid in full. A zero probe additionally reproduces the complete historical ordinary suffix command/event tape through its endpoint.

All 44 suffixes completed without censoring. For every branch, the target next ball's far contact, near bounce, upstream receive line and requested target are **binary identical** to the stock branch. These native fields are separate evaluator-only comparisons. The prior paid outgoing tape remains unchanged through the public fork; no intervention re-aims or replaces the opponent's next ball. Its original reactive, continuously random draw law is independently checked against the recorded requests.

The sealed protocol is `435adf12e5a0a201ef857b8d4fb22230c2ca9dbc64d261057207d0ea31a61145`. It fixed every case, coefficient, duration, stopping calculation, geometry check, balanced sign order, reward and resource cap before physical testing. Four separate release contexts with independently redrawn reply seeds were also registered in `protocol.json`; none was run because the low-gain gate failed.

## Actual authority, reward and limits

This was not a zero-action test. On 9060 each probe changed 48 outbound control clocks, with maximum joint displacement at inbound handoff up to 0.207 rad relative to stock. On 12144 each changed 50 clocks and the largest handoff difference was 0.280 rad. On that second low ball, the eventual actual paddle contact differed from stock by up to **0.1049 rad joint position** and **0.9489 rad/s joint velocity**. Several later issued action sequences also differed materially; the change was not uniformly erased before the ordinary strike. Nevertheless all ten probes touched without earning a legal return. On 9060 none touched.

Each candidate scored two actual target payments and two actual physical answers across the four contexts. Under the declared utility `own legal return + 0.4 × actual next opponent answer`, all five positive-minus-negative reward contrasts are exactly zero. There is no reward-supported per-joint update in this bounded screen. No proxy distance, touch bonus, chosen successful endpoint or privately solved motor path was substituted for the missing reward. The ordinary successes were protected in this small comparison, but that does not make the action family useful.

This closes the tested bounded prior-stroke stopping-state retention family. It does not prove that other coordinated postures, a different learned workspace or retraining a receiver from a new body state cannot help. The screen covers only two familiar low failures and two routine controls, and provides no independent transfer or reliability claim.

## Receipts, cost and reproduction

`practice.json.gz` contains every actual action/event/placement tape, encoder-derived stopping endpoint, reference, changed command relative to the contemporaneous ordinary command, handoff, contact-body measurement and completion flag. Its SHA-256 is `a72e3fe08625428c1abace17db167c85403c5e6893c5b517fcf06584181f89fb`. `summary.json` independently audits literal stock parity, exact incoming equality, physical reward, frozen source hashes, the ordinary opponent law, command/grip bounds, body effects and all prefix/suffix acquisition costs.

One nice-5 native worker executed **6,364 actual control ticks**: 502 shared-prefix ticks plus 5,862 branch-suffix ticks. It captured **3,155 new stereo exposures** and used **144.753 CPU seconds / 278.550 wall seconds**, including the normal planner and acquisition/receipt work. There were no additional native reserve, training, qualification or video runs. Evaluator snapshots are a practice scaffold and are never live policy inputs.

Recompute the independent report without taking new native steps:

```sh
PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /workspace/Fly-Connectome/.venv/bin/python \
  -m scripts.experimental.tt201_stop_report
```

The scoped actor/runner is `scripts/experimental/tt201_outbound_stop.py`. Its source hash frozen by the protocol is `7e8b251f8b7669ab9cc3eaf40f971c15370f6c1b6b25358411479738507bd785`. `seal` and `run` refuse to overwrite their existing artifacts. Zero-step checks before dispatch covered distinct fit timestamps, causal cue admission, exact zero fallback, own-state target construction, unchanged grip and inbound handoff. The stock baseline modules were not edited.
