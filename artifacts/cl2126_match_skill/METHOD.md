# CL2126 · Method and reproduction

[Initial protocol](PROTOCOL.md) · [Additional workspace](WORKSPACE.md) · [Earlier response](LEAD.md) · [Locked transfer](TRANSFER.md) · [Lock with development assignments](lock.json)

## Public readout

Wrap a CL2095-compatible player with `scripts.continual.match_skill126_live.extend(base, skill)`, where `skill = scripts.continual.match_skill126_live.load(files)`. This is an experimental adapter. The earlier player supplies its existing CL2091 skill and maintains its ordinary writes. There are no additional parameter updates. No call to an optimizer, simulation state, native predictions or trajectory search enters that extension. A regularized local linear readout of acquired joint angles, rates and timing gives five continuous joint rates. The optical floor support is retained during the stroke. No physical recommendation.

* On a preparation previously considered low or ordinary, the [high readout](../../scripts/continual/match_skill126_lead.py) listens for public receipt and an inward packet. Four reads after that packet it queries the prior CL1969 predictor. Its frozen support requires predicted height above 1.18 m, absolute lateral position at least .20 m and elbow reference below −.94 rad. The high rear drive starts then. At the usual cue its joint rates are updated from the new flight and current reference, preserving the preceding rate. The existing CL1969 optical revision can make another update during the stroke. No future branch or time to cue is supplied.
* Else on ordinary rejoin and wait cues, the [new readout](../../scripts/continual/match_skill126.py) uses the original first four commands and then the CL2091 optical correction. Forecast shift must reach three control intervals and height must be within .76–1.18 m. The median training cost of the closest 20 fits must stay under the upper boxplot fence on log(1 + cost) from practice, 64.72 in original units. A single weighted local linear fit on 128 prior examples supplies joint references, rates and time. Rate transitions retain the last issued rate at their origin, reach an approximately constant velocity through impact and taper to rest. Targets, commands, and the measured floor response can all be limiting.
* The [public check](adapter.json) drives the wrapper on the unmodified CL2100 online and frozen histories. Each original action is returned to the underlying player. End memories are checked. First proposals are compared to the native branches for the included unique prefixes. Later commands of those branches are regenerated separately from their own measurements. This does not show how carry would evolve after an intervention.

## How the decisions were acquired

[299 distinct earlier approaches](acquisition.json.gz) yielded 8,930 joint transitions and 197 optical departure observations. On near-constant commanded velocities with measured tracking, a per-axis least-squares fit estimated position lag. Signed available rates were bounded with high quantiles of joint increments. The estimated vertical discrepancy of the four-read forecast at y = −1.53 m was about 12 mm at the median and 39 mm at the 90th percentile. The corresponding time discrepancy approached half a control interval at the 90th percentile.

[Practice](../../scripts/continual/match_skill126_fit.py) used the prior rotary model of the paddle, CL159 shift, measured departures and mirrored arms. A finite optical teacher varied contact joint angles and velocities, time and landing. Its error terms penalize off-center contact, joint stops, excess travel from the moving arm or its current reference, poor clearance, speed error and net risk. The estimated impact coefficients came from regression on the observed inbound velocity, normal movement of the local blade patch and normal inbound velocity. All practice remains outside the player. No backpropagation. Each of 7,176 perturbed inputs received a fit at the center alone, and a fit also optimizing the launch from blade poses half a read earlier and later. [Fit](timed.json) · [Bank](timed.npz)

The [pilot](pilot.json.gz) and [development](development.json.gz) include all options on physical approach cuts. Trying to replace all movements lost nominal returns. A [further fit](reach.json) used both measured initial and four-read arm configurations and allowed an alternative forehand solution. Only 70 of 6,510 forward fits cost less than 20, compared with 8,489 of 9,568 rear fits. The [additional timing comparison](reach-development.json.gz) also fell short. No broad replacement was selected.

In [the earlier-response comparison](advance.json.gz), 48 activations included 38 prior wins. Early high rear use achieved 41, the same rear motor starting at the ordinary cue 24, early front one, front at the cue zero. All three nominal rear displacements were central. The .20 m lateral restriction was retrospective. So was the three-interval timing rule. Combined, 26 early and eight delayed uses gave 243 of 267 on development, vs 235 prior, with 231 three-height wins vs 224. These histories were used to choose support and are unsuitable for confirming those gains.

## What was graded

These are conditional observations from prior verified native matches under their original online, frozen or reference histories. A public prefix comprises the cue, five optical packets, preceding command and encoder observation, initial encoders and initial reference. Exact duplicates are omitted across stages in acquisition, development, transfer order, then in archived panel order. Early preparation was also screened on non-high historical branches outside rejoin and wait. All earlier and later activations are included. A case where the arm hits the ball differently may yield a very different subsequent reply.

The [verification](../../scripts/continual/match_skill126_verify.py) keeps each archived command when the rule abstains. Earlier activation starts with an isolated arm replay from recovery +8 using the previous preparation through first divergence. Native ball and environment conditions are restored at cue with the changed arm, as in CL1969. The previous optical track is kept, which assumes the incoming track and cue remain available. Each stroke is reissued with local feedback for up to 46 commands or earlier native termination. Three-height credit requires winning at nominal and at fixed-action ±1 mm incoming height perturbations. First hits and nominal awards of prior movements must match the archive. Unchanged cases have one native reissue and two shifted checks. Each changed case also has the new movement and a matched action control.

Clearance is measured separately at 480 Hz on changed and prior activations, including the entire corresponding earlier preparation. Measurement can end before 46 reads when the local evaluator stops. The motion comparison spans first altered preparation minus one reading when applicable and otherwise starts at cue, ending by the earlier first impact or historical approach boundary. RMS speeds use the five issued normalized rates or measured radians per second. Jerk is normalized by RMS speed. Rapid reversals count pairs of sign changes within three reads, with absolute neighboring rates or measured increments above .001. Holds use issued magnitude below .001 per joint. Exit distributions use successful returns only and therefore reflect different populations. No inference about real camera fidelity, retention over whole games, game length or online learning.

## Reproduce

Use a separate copy of the table-tennis branch with the earlier artifacts and scripts plus the four protocol documents here. Generated CL2126 outputs must be absent. The commands below run no game launcher. Nested pins use repository-relative names. Run time changes generated hashes.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 3 .venv/bin/python -m scripts.continual.match_skill126_cases
taskset -c 3 .venv/bin/python -m scripts.continual.match_skill126_fit
taskset -c 3 .venv/bin/python -m scripts.continual.match_skill126_trial pilot
taskset -c 3 .venv/bin/python -m scripts.continual.match_skill126_trial development
taskset -c 3 .venv/bin/python -m scripts.continual.match_skill126_reach_fit
taskset -c 3 .venv/bin/python -m scripts.continual.match_skill126_reach_trial
taskset -c 3 .venv/bin/python -m scripts.continual.match_skill126_lead_trial
taskset -c 3 .venv/bin/python -m scripts.continual.match_skill126_lock
taskset -c 3 .venv/bin/python -m scripts.continual.match_skill126_verify
taskset -c 3 .venv/bin/python -m scripts.continual.match_skill126_adapter
taskset -c 3 .venv/bin/python -m scripts.continual.match_skill126_score
taskset -c 3 .venv/bin/python -m scripts.continual.match_skill126_diagnosis
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_match_skill126.py
```
