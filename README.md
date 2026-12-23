# Fly-Connectome

Can an online learner use successes and mistakes to improve on a new task
while retaining earlier skills? This project studies that question across
games, robot bodies, camera positions and physics, without backpropagation.

[Watch the SO-101 simulations](artifacts/so101_replays/README.md) ·
[Research handoff](docs/reconstruction/HANDOFF.md) ·
[Next experiments](docs/reconstruction/NEXT_SESSION.md)

**On `real-bouncing`** start with [From simulated table tennis to a real SO-101 paddle](docs/reconstruction/REAL_BOUNCING_TRANSFER.md).
It connects CL694 to [the latest physical attempts and joint traces](artifacts/real_bouncing/desk65/README.md)
and [115 transfer studies](artifacts/real_bouncing/STUDIES.md). Sustained physical bouncing remains unverified.

## Research frontiers

| Objective | Results and open questions |
|---|---|
| Visual learning | [Production motion forecasts](docs/plans/2026-09-26-m1a5-production-review.md) and [M1B reconstruction](docs/reconstruction/2026-10-15-m1b-foundation.md) |
| Transfer between games | [Changing Pong conditions](docs/reconstruction/2026-11-19-pong-transfer-progression.md), [alternating Pong and Breakout](docs/reconstruction/2026-11-20-arcade-alternation-results.md) and [air hockey](docs/reconstruction/2026-11-20-air-hockey-pong-wall-transfer.md) |
| Transfer between bodies | [From carriage to arm](docs/reconstruction/2026-11-20-cross-body-transfer.md) and [adapting to a changed arm](docs/reconstruction/2026-11-21-continual-arm-adaptation.md) |
| Direct joint control | The [SO-101 learner](docs/reconstruction/2026-12-12-direct-learner.md) achieved a [median of 40.5 across 48 fresh starts and a verified 340](artifacts/tt905_confirmation/README.md) against the standard opponent. The [rapidly varying opponent](artifacts/tt2280_fresh_switch/README.md) remains a challenge at a median of 1 across 12 fresh starts. |
| New cameras and skills | [Wrist-only paddle bouncing](artifacts/tt2380_wrist_timing/README.md) reached 30 flights on all four simulated first drops with both table-derived and fixed timing. The [skill switch](docs/reconstruction/2026-12-12-skill-switch.md) used a supplied bounce controller. The benefit of prior table experience remains open. |
| Continual learning | [Compare online, frozen and cold starts](docs/reconstruction/NEXT_SESSION.md) and [score retained and displaced wins](scripts/continual/score.py) to check whether new experience helps on different arrivals. |

## Branches

[main](https://github.com/rruhland/Fly-Connectome/tree/main) brings together verified work across objectives.
The [table-tennis](https://github.com/rruhland/Fly-Connectome/tree/table-tennis) branch contains the source SO-101 research.
Keep the shared learner and real transfer work on [real-bouncing](https://github.com/rruhland/Fly-Connectome/tree/real-bouncing).
The branches share the full history through the December 13 research checkpoint.

## Visual learning baseline

The production M1A.5 baseline uses grayscale frames plus events, locally learned
context and probabilistic motion forecasts. Measured MaleCNS circuitry remains a
candidate central-learning prior for M1B. No backpropagation is used by this baseline.

The hybrid probabilistic visual candidate was approved for production
on 2026-09-27. See the [September roadmap](docs/plans/2026-09-27-m1a5-to-m1b-roadmap.md)
and [evidence/limits](docs/plans/2026-09-26-m1a5-production-review.md).
The original connectome/SNN-only design is preserved for historical comparison.

## Setup

Python 3.11+ and PyTorch 2.5+ are required. Install the appropriate PyTorch CPU or CUDA
distribution for your machine, then install this package and its data/test extras:

```powershell
py -3.11 -m venv .venv
.venv/Scripts/python -m pip install -e ".[data,test]"
.venv/Scripts/python -m pytest -q
```

CUDA tests skip explicitly if CUDA is unavailable. This development checkout currently
uses CPU-only PyTorch; CUDA correctness and performance are not yet established.

## Production visual state

```python
from fly_connectome.vision import load_default

vision = load_default()  # approved weights included in the installed package
state = vision.step(events, frame, learn=True)
vision.save("visual-learning.pt")
```

Inputs are dense CPU tensors: events `[2,64,64]` (OFF then ON), grayscale frame
`[64,64]`, values in `[0,1]`. Inputs are evaluated in float32. Pass `None` for a
known missing camera frame. Use a fixed, declared sample cadence. Output separates
observations, carried hypotheses and mixture forecasts with horizons 1/4/8 camera
samples. Mean forecasts may lie between plausible futures. Intervals are marginal,
not joint confidence guarantees. `learn=True` updates context/dynamics/calibration
from real endpoints; the pretrained sensory credibility filter stays fixed.

`ProbabilisticVisualState.load(path)` restores learned parameters into a new scene;
it does not restore active identities or pending deadlines. `reset_state()` starts
a new scene while preserving learned experience. This CPU implementation is tested
on compact synthetic patterns; general natural-camera understanding is not claimed.

`load_default()` uses the approved eight-step predictor with a four-step fallback.
The long-history bank starts empty; both outcome banks retain new examples, so
storage and retrieval cost grow with experience. Context corrections abstain on
axes where retrieved outcomes conflict, while context learning stays enabled.
Checkpoints save as version 3. Versions 1 and 2 retain their original rules when
loaded; `load_legacy_default()` retains the original bundled baseline. Upgrade a
version-1 model explicitly with `vision.upgrade_temporal_context()`; it preserves
learned priors and starts a fresh scene. See the
[promotion findings](docs/experiments/2026-09-27-context-consensus-findings.md).

For central learners, preserve the structured beliefs and optionally add sparse
transport features (IDs route history but never become numeric features):

```python
from fly_connectome.vision import VisualStateEncoder

encoder = VisualStateEncoder(64, 64, sample_period_seconds=0.02)
central_input = encoder.encode(state, frame)
# Reset both vision and encoder at actual scene boundaries.
```

The adapter retains every forecast mode and exposes measured motion, evidence age,
coarse image context and sparse indices/values. Its pooled code is not a substitute
for the full predictive distribution or a proven control representation. See the
[interface contract](docs/plans/2026-09-27-central-visual-interface.md).

For recorded streams, save `events[T,2,H,W]`, `frames[T,H,W]`, and optionally a
boolean `available[T]` in a tensor dictionary, then run:

```powershell
.venv/Scripts/python -m fly_connectome vision-run camera-stream.pt --learn --output visual-states.pt --save visual-learning.pt
```

This command records every returned state for offline inspection. For live training,
call `step` directly and consume/discard each output instead of accumulating logs.
The new vision entrypoint defaults to the approved checkpoint. The graph commands
below preserve the earlier research path; they do not yet connect this state to a
new M1B controller.

## Legacy measured-graph experiments

The pinned inputs are official [MaleCNS v1.0 downloads](https://male-cns.janelia.org/download/).
The source manifest includes URLs, byte counts and SHA-256 checksums. Downloads total
approximately 5.8 GB; extraction requires additional RAM and disk space. Raw inputs,
derived caches, checkpoints and runs are ignored by Git. Existing inputs must match
the recorded hashes; a modified input fails verification rather than being overwritten.

```powershell
.venv/Scripts/python -m fly_connectome download
.venv/Scripts/python scripts/prepare_malecns.py
```

Selection rules are fixed in `extraction.Selection` before any training: right optic
lobe, named visual seeds, measured paths toward bilateral DNa02, explicit reciprocal
expansion and bounded SCC inclusion. The final roster has every induced directed
edge; T1/T3/T5 retain the same roster. T5 is selected only if anatomy passes, otherwise
T3 is considered. Failure of both stops initialization. No threshold is chosen by score.

Each ordered body pair becomes one edge, initialized linearly from contact count.
Signs use curated ground truth or confident individual/cell-type transmitter evidence.
The fixed current-model convention treats acetylcholine as excitatory and
glutamate/GABA/histamine as inhibitory; it is not a claim about every receptor.
Unresolved signs are excluded before extraction and missing required populations fail.
The manifest preserves sign evidence, body IDs, source checksums, ROI metadata,
recorded soma positions, pathway partitions and the default fixed delay model.

## Train in stages

```powershell
.venv/Scripts/python -m fly_connectome init --stage M1A --output checkpoints/visual-initial.pt
.venv/Scripts/python -m fly_connectome train checkpoints/visual-initial.pt --steps 1000 --output checkpoints/visual-trained.pt
.venv/Scripts/python -m fly_connectome init --stage M1B --output checkpoints/pong-initial.pt
.venv/Scripts/python -m fly_connectome init --stage M1B --warm checkpoints/visual-trained.pt --output checkpoints/pong-warm.pt
.venv/Scripts/python -m fly_connectome train checkpoints/pong-warm.pt --steps 31000 --output checkpoints/pong-trained.pt
```

These are example run lengths, not a claimed sufficient training budget. M1A runs an
open-loop scripted Pong stream on the visual-only induced graph. M1B preserves matching
visual weights and adds measured central/motor pathways. `--threshold 1`, `3` or `5`
changes only the measured edge mask. `--seeds 1,2,3` enables shared-weight batching;
B=1 is canonical. `--device cuda` selects the same tensor implementation on CUDA.

The default reward schedule bootstraps for 10,000 environment steps, fades over the
next 20,000, then uses score only. There is one miss penalty. Reward never enters the
observation path. Scores reset body/actuator state but preserve neural dynamics,
eligibility and event-camera reference. Checkpoints include pending weight proposals
and all private state for exact resume. Ctrl+C requests a save at a synchronization
boundary. The CLI prints coarse metrics; no full spike histories are logged in training.
Use `--threads 4` to set the CPU thread count and `--checkpoint-every 1000` for
periodic saves. The worker also saves periodically and on safe stop.

Predictive edges use their local signed causal eligibility and the difference between
next-tick feedforward observed current and the preceding recurrent predicted current,
normalized by the fixed firing threshold. Feedforward observation edges do not receive
prediction-error updates. Behavioral edges use arrival-timed pair STDP eligibility.
Homeostasis integrates elapsed simulated time and does not force minimum firing.
No rule creates edges or changes fixed signs.

## Evaluate and diagnose

```powershell
.venv/Scripts/python -m fly_connectome evaluate checkpoints/pong-trained.pt --initial checkpoints/pong-initial.pt --seeds 1001,1002,1003 --steps 10000 --output runs/evaluation.json
.venv/Scripts/python -m fly_connectome diagnose checkpoints/visual-trained.pt --output runs/flash.pt
.venv/Scripts/python -m fly_connectome diagnose checkpoints/visual-trained.pt --silence L1,L2 --output runs/flash-silenced.pt
```

Evaluation creates fresh private state on held-out seeds, loads weights read-only and
has no plasticity object. It compares learned, frozen, random-motor and scripted
controllers under fixed physics, with hit shaping zero. Reports distinguish local
current prediction from sensory-event prediction, each against persistence. Acceptance
still requires measured post-fade learning, baseline improvements, stable activity and
CPU/CUDA parity; the software does not manufacture a success verdict.
For M1A checkpoints, `evaluate` compares trained and initial weights on the same
scripted held-out sequences and reports per-cell-type spike counts. Comparison
rejects different neuron dynamics, sensor mappings or delay/pathway assignments.

Probe JSON can specify `kind` (`flash`, `moving_edge`, `target`, `neighbor_sequence`),
`steps`, `start`, `duration`, `x`, `y`, `radius`, `direction`, `speed`, and `polarity`.
Diagnostic bundles include source checkpoint hash, graph manifest, stimulus, seed,
backend, spikes and population responses. They never overwrite the checkpoint.

## Optional local browser interface

```powershell
.venv/Scripts/python -m fly_connectome.ui.server checkpoints/pong-warm.pt --directory runs/training-ui
# In another process, for frozen evaluation:
.venv/Scripts/python -m fly_connectome.ui.server checkpoints/pong-trained.pt --evaluation --port 8766 --directory runs/evaluation-ui
```

Open the printed loopback URL. Start, pause, resume, safe stop, save and reset commands
are handled by an independent worker at synchronization boundaries. Restarting from
initial weights requires explicit confirmation. Closing/reloading the browser or
server leaves the worker running. The sampled preview uses actual environment state,
is labeled delayed, and uses bounded latest-value shared memory. Without a subscriber,
capture/serialization is disabled. Training never streams weights, eligibility or spikes.

Evaluation offers slower playback, single-step, control comparisons, visual probes,
recorded anatomical positions and measured-connection inspection. Missing positions are
not fabricated. UI completeness and the <=1% throughput target remain verification
items in the continuation ledger.

Pass `--comparison-checkpoint checkpoints/visual-initial.pt` (repeatable) to an
evaluation server to make additional read-only checkpoints available to probes.
Each UI probe saves a separate bundle under the run's `diagnostics/` directory.
Choose Response A/B and a cell type to compare traces, latency, mean rate and
sparsity; scrub Replay tick to show its stimulus and recorded anatomical activity.
Anatomical overlays match body IDs across different graph sizes. Event viewing
supports raw latest samples and accumulated frames. Diagnostic results remain
exploratory and separate from training.

## Original M1A pilot

The first real T5 M1A pilot (3,000 training steps, seed 1) did not establish learned
visual dynamics. On held-out seeds 1001/1002, only L1-L3 spiked; T4/T5 and projection
populations were silent. Initial and trained predictions both beat persistence,
but differed negligibly from each other. This is not milestone success. The
zero-background LIF model and positive-only L1 ON injection motivated the approved
operating-point correction below. See `docs/experiments/2026-09-17-m1a-pilot.json`.

The fixture producer benchmark produced byte-identical headless/preview checkpoints.
Its noisy median timing showed no measurable overhead, but excludes browser/server
CPU contention; the full <=1% UI acceptance check remains open. CUDA tests are skipped
on the current CPU-only PyTorch installation.

## Approved resting-current experiment

`configs/resting-v1-provisional.json` supplies fixed cell-class currents/timescales
and signed lamina contrast transduction (ON hyperpolarizes, OFF depolarizes).
It was selected on frozen non-Pong edge probes from a six-candidate preregistered
grid. Parameters are explicit spiking-model approximations, not measured firing
rates. Topology, signs and plasticity rules are unchanged. There is no firing floor.

```powershell
.venv/Scripts/python scripts/calibrate_resting.py
.venv/Scripts/python -m fly_connectome init --stage M1A --profile configs/resting-v1-provisional.json --output checkpoints/resting-v1-visual-initial.pt
.venv/Scripts/python -m fly_connectome train checkpoints/resting-v1-visual-initial.pt --steps 500 --threads 4 --checkpoint-every 100 --output checkpoints/resting-v1-visual-trained.pt
.venv/Scripts/python -m fly_connectome evaluate checkpoints/resting-v1-visual-trained.pt --initial checkpoints/resting-v1-visual-initial.pt --seeds 1001,1002 --steps 500 --threads 4 --output runs/resting-v1-heldout.json
```

Omitting `--profile` preserves legacy dynamics. Existing checkpoints are not
converted; schema 2 records the profile and sensory-current state for exact resume.
Use the same profile for later warm expansion. Fresh evaluation uses a fixed
no-event neural warm-up, while exact training resume restores the saved state.
Diagnostics report baseline firing and responses above baseline; signed contrast
evaluation labels its target encoding and includes a zero-event predictor.

The correction restored first-order medulla modulation in controlled probes, but
T4/T5 and projection populations remained silent. The profile is provisional;
useful learned prediction and score-only Pong behavior are not established.

The 500-step pilot reduced held-out local-current MSE from 0.00440 to 0.00235,
but persistence remained better (0.000350). Sensory-event MSE worsened slightly
and did not beat the zero-event baseline. Results and the expanded edge/flash
probe suite are versioned under `docs/experiments/2026-09-18-resting-v1-*.json`.
The user subsequently approved signed-current prediction: new experiments use
`configs/resting-v1-signed-prediction-v1.json`. The local update equation stays the
same; bounded observations and predictions now retain their sign. Old checkpoints
retain rectified encoding, and incompatible warm expansions/comparisons are rejected.

## Motion-population correction

Frozen input tracing found existing excitation reaching T4/T5, but voltages stayed
below 0.124 against threshold 1. `configs/resting-v2-motion-provisional.json` adds
a fixed subthreshold current of 0.95 to annotated T4/T5 classes using the existing
class-dynamics mechanism. It is the smallest qualifying tested value from a frozen,
non-Pong calibration. It changes no synapses, signs or local learning rules.

Multi-direction/speed and flash probes now produce T4/T5 activity. Silencing their
measured non-motion inputs eliminates all of it, confirming dependence on the circuit.
T5 has a strong OFF-edge response; T4's polarity tuning remains imperfect. These are
spiking-model calibration results, not measured physiological parameter estimates.
See `docs/experiments/2026-09-18-motion-operating-point.md` for evidence and limits.

```powershell
.venv/Scripts/python -m fly_connectome init --stage M1A --profile configs/resting-v2-motion-provisional.json --output checkpoints/motion-v2-visual-initial.pt
.venv/Scripts/python scripts/validate_visual_profile.py checkpoints/motion-v2-visual-initial.pt --output runs/motion-v2-probe-suite.json
.venv/Scripts/python scripts/validate_visual_profile.py checkpoints/motion-v2-visual-initial.pt --silence-motion-afferents --output runs/motion-v2-afferents-silenced.json
```

The corrected profile's 500-step M1A pilot retains T4/T5 activity after training.
Held-out sensory-event MSE improves by 10.4% and beats persistence, but still loses
to the zero-event control. Full results and checkpoint hashes are in
`docs/experiments/2026-09-18-motion-v2-heldout.json`. M1A scientific acceptance and
score-only Pong learning remain unestablished.

## Optional compiled CPU training

For B=1 on CPU, build the explicit native backend with a C++/OpenMP compiler
(GCC13 was tested on Windows). No compiler is downloaded automatically.

```powershell
.venv/Scripts/python -m fly_connectome build-native --output runs/native_cpu.dll
.venv/Scripts/python -m fly_connectome train checkpoints/event-v1-combined-rate-10000.pt --steps 1000 --threads 1 --native-library runs/native_cpu.dll --native-threads 4 --metrics events --output checkpoints/native-continuation.pt
```

The native backend retains measured edges/signs, every neural tick, local updates
and synchronization. It is opt-in; omit `--native-library` for the tensor reference.
Checkpoints resume with either backend. Rebuild the library after native ABI
updates. CUDA and multiple environments currently use the tensor reference.

`--metrics events` pauses dense all-neuron MSE logging while retaining all model
updates, spike counts and sensory-event scores. The UI labels dense logging as
paused. Evaluation always collects full metrics. Use `--metrics full` to resume
dense logging; counts include only samples actually recorded.

Throughput evidence and remaining realtime work are in
`docs/plans/2026-09-20-realtime-training.md`. Faster execution does not establish
effective anticipation; M1A scientific acceptance remains open.

The approved deferred-learning experiments and exact sleeping-neuron probe are
reported in `docs/experiments/2026-09-20-deferred-execution-results.md`, including
reproduction commands and numerical differences. The geometric experiment is
separate from the default backend; exact neuron sleeping was slower and was not
adopted. A broader event-driven neuron prototype remains a proposal requiring
approval in `docs/plans/2026-09-20-event-driven-neuron-proposal.md`.
