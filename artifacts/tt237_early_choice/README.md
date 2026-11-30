# The visible paddle carries lane information, but did not select early preparation

Do not run a new native selection course from this readout. At the actual public
TT228 preparation deadline, correctly matched far-paddle views improved lateral
prediction but did not identify compatible opportunities better than the
outgoing ball alone. The conservative decision abstained on every held fork;
forcing a quarter-budget selection captured no additional compatible arrivals.
This is insufficient decision evidence, not proof that early intent is unknowable.

## The fixed decision and its public targets

TT228 physically attained a new interior return after starting preparation at
clock30, first changing a command at31. That successful start preceded far
contact by roughly210ms. Starting only after the first raw incoming direction or
first usable forecast failed on the same arrival. Intermediate start times were
not swept, so210ms is an observed useful reference lead, not a universal
hardware deadline.

This audit uses the exact causal TT228 preparation schedule: the publicly seen
outgoing feeding ball crosses y=+.64m; interpolate that crossing and add the
actual learned startup delay,3.3840826 controls. Round as the controller does.
Only the latest scheduled30Hz image at or before that decision is available,
with at most one control of image age. Native far-contact times do not set the
deadline; they grade its lead afterward.

The existing TT50 archive contains24 ordinary outgoing situations, each with
six actual, continuously randomized physical partner replies. The historical
first16 releases train and last8 hold. No donor12968 or TT228 selected difficult
source is in this fork corpus. These held trajectories were inspected in earlier
studies, so they are release-disjoint historical evidence, not unopened trials.

The teacher target is the ball later observed publicly at y=-1.10m, including
misses. It is projected190mm to y=-1.29 using the existing TT51 short-flight
gravity/.98vy convention. The demonstrated TT228 shot's corresponding later
public target is (x,z,vx,vy,vz)=(.1655,.9763,−.9175,−4.0961,.6902).
This avoids treating its much earlier and less accurate first forecast as the
actual later trajectory. An arrival is called **compatible**, solely as a
decision proxy, if its lateral/vertical/toward-near velocity differences fit the
already frozen registrar widths: .14m/.075m/1.2m/s. Those are the actual
registration feature directions, rather than a named stroke or opponent goal.
Compatibility does not label whether preparation beats ordinary control.

The fixed readout uses the existing90D descriptor: six outgoing-ball fields,
plus current, recent motion and mean two-eye paddle silhouette measurements
over four past frames. Its kernel and .22 regularization are fixed from the
existing reader. There is no feature, model, threshold or camera search.
The outgoing-only ablation has the corresponding ball kernel. A cyclic
within-outgoing-shot mismatch replaces only the paddle-history block with a
different real aim fork, preserving the actual ball state. No seed, goal,
partner state, far action, private contact phase or reward trains a readout.

## Held result

All48 held forks across8 releases have supported descriptors;11 meet the public
compatibility proxy. The narrower crop lacks the raw feed crossing on9 training
releases, leaving42 training forks across7 releases. This coverage limitation is
retained, not concealed as16 fully observed training releases.

| Input | Lateral MAE | Height MAE | Compatibility Brier | Investments at .75 | Compatible captures in forced top12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Own outgoing ball alone | 13.07cm | 2.91cm | .2104 | 0 | 2 |
| Correct ball + visible paddle | **11.00cm** | **2.83cm** | .1922 | 0 | 2 |
| Same ball + wrong fork's paddle | 13.68cm | 2.91cm | .2078 | 0 | 4 |

The correct view improves the normalized lane/height error12.0% over ball-only;
the preregistered minimum was15% against both controls. Its compatibility score
never exceeds .572, so the fixed .75 investment threshold captures nothing.
The regression score has not been established as a calibrated probability.
Zero false investments obtained by universal abstention are not a useful motor
selection. The forced-budget ranking is diagnostic only: its2/12 compatible
choices do not beat the ball-only2/12, or mismatched4/12.

There is nevertheless real lateral information. After subtracting each identical
outgoing shot's mean prediction error, lateral MAE is12.51cm for ball-only,
10.35cm for matched paddle and13.62cm for mismatch. Height remains1.97/1.94/2.03cm.
The matched compatibility Brier .1922 is almost the unchanged training-prior
baseline .1930. These post-fit decompositions add no fitted variant or new
decision rule. They distinguish a weak useful direction from a reliable
prepare-versus-ordinary decision.

Timing is also restrictive: only16/48 decisions precede far contact by at least
210ms. Lead-time median is167ms,10th/90th percentiles71/279ms, range8/317ms.
The same public feed trigger does not preserve the teacher's available lead
across all outgoing balls and physical partner replies. Those private contact
times are audit fields only; a deployed selector cannot use them to keep the
favorable subset.

## Bounded archive-completion check

After the negative primary result, a separate amendment attempted to recover
the missing training crossings using the already saved full-view public ball
tracker. It fixed every other model, target and decision setting, and required
all48 held clocks and feature vectors to remain bitwise unchanged **before any
refit**. The existing tracker could recover77 training rows, but changed held
clocks/features for12 forks on two releases. The parity gate failed, and no
refit ran. This result does not substitute a second timing convention for the
primary experiment. A tracker-propagated crossing is legal public evidence,
but it is not the same measurement as the missing raw crop crossing.

The primary check used3.991CPU/4.428wall seconds; completion used
3.864CPU/4.407wall seconds. Imports, the initial detector/calibration probe and
descriptive arithmetic are outside those worker clocks. All of TT237 used
**zero native physics controls, camera renders, new motor choices or new games**.
No worker remains active. The other agents' ordinary games were not modified.

## Recommendation and reproduction

Keep the current early motor assessment separate. TT235 must first establish a
real, transferable prepare-versus-ordinary payoff trade; this archive supplies
no such label. The visible paddle's lateral signal does not presently justify
borrowing that movement. Do not promote a lower confidence threshold, a favored
timing subset or another silhouette model from these held results. A later gate
learner would need actual contrasting outcomes from the qualified motor family,
with contemporaneous public views before its required start, rather than only a
forecasting improvement.

[protocol.json](protocol.json) was sealed at
`7e38bf487b21835af6a3a20c34e9d3ccefd19a0f3a32357e3fa30af90c2ff3ea`.
[summary.json](summary.json), [measurements.json](measurements.json) and
[held-predictions.json](held-predictions.json) retain all predictions, timings and
absent observations. The separately declared [completion.protocol.json](completion.protocol.json)
and [completion-summary.json](completion-summary.json) preserve the failed
coverage repair, and [context-audit.json](context-audit.json) records the
descriptive arithmetic. Raw RGB/source hashes are pinned; existing raw archives
are reused without modification.

```sh
env PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 10 \
  /workspace/Fly-Connectome/.venv/bin/python -m scripts.experimental.tt237_early_choice run
env PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 10 \
  /workspace/Fly-Connectome/.venv/bin/python -m scripts.experimental.tt237_track_completion run
env PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 \
  /workspace/Fly-Connectome/.venv/bin/python -m scripts.experimental.tt237_context_audit
```
