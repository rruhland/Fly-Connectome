# CL1842 · What happens when movement memory crosses tasks?

**The arm benefits from its own recent experience. Sharing the entire memory can make the first prediction badly wrong.** On the first recorded Desk movement an estimate drawn from table tennis predicted −121.4 wrist counts across two reads. The wrist moved zero. Later Desk forecasts improved over fixed memory, but isolating the Desk experience did slightly better than the primary shared predictor. No motion was issued from this test.

## Causal prediction

Use the [CL1716 stream](../cl1716_recorded_reentry/README.md), 228 table movements, 24 simulated bounce movements and 18 recorded Desk 65 activations across four interleaved groups. Follow [CL1807 timing](../cl1807_recoil_tree/TIMING.md). Only the current first 60 Hz write and earlier commands are known at the 30 Hz table observation. The score uses the actual measured change two samples later. This includes effects of later writes, and two reads need not take equal time on the real arm. Compare rounding Desk measurements to counts and retaining the exported numbers.

Use the three latest issued changes, two observed increments and .55 times the cumulative discrepancy between commanded and measured travel. Assume matched starting positions. Add reciprocal age and twice the cumulative absolute tracking error divided by two plus cumulative absolute travel of commands and encoders. Compute the tracking error relative to the previous command increment. Distances use these public observations only. An example becomes available once both future observations have arrived. Distances can be evaluated in batches. Retrieval excludes every later example and all incomplete targets on this movement.

Retrieve the seven nearest prior examples including ties at the boundary. Weight by the inverse square of .05 plus squared distance. Normalize movement by its Euclidean norm with a two-count floor, then rescale the retrieved target by the ratio of query to example scale clipped to [.25, 4]. The absolute comparator divides features by twelve and leaves targets unchanged. The shared predictor has no task key. Restricting to a single source uses the true data origin as an informative control.

## Late blocks

5,856 eligible targets in all. Score each movement by the mean absolute error across joints and its first five eligible decisions. Average over the last two groups. These include all eight Desk Reactive 8 activations after ten Reactive 7 records. Counts are for the rounded version.

| Source | n | Last speed | Reset | Previous and current | Fixed after group two | Own source | Shared | Omit context | Absolute |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Table | 115 | 10.049 | 30.968 | 11.203 | 1.459 | 1.345 | 1.345 | 1.333 | 1.566 |
| Bounce | 12 | 5.161 | 4.940 | 4.818 | 2.385 | 2.091 | 2.091 | 2.266 | 2.130 |
| Desk | 8 | 4.467 | 4.297 | 2.681 | 2.045 | 1.367 | 1.391 | 1.359 | 1.255 |

At exported precision, Desk own / shared / absolute are 1.384 / 1.398 / 1.261. Omitting simulated bounce from retrieval reproduces the rounded Desk own result. Omitting table has no effect to three decimals. Without Desk the same shared forecast gets 8.605. The absolute alternative changes both the distance and rescaling and loses on later table predictions. No common rule passed the transfer requirement.

**Source dependence.** The simulated bounce trajectories already use Desk-derived response and disturbances, including a detrended tail from attempt 56. See the simulation path through session_play, recall_plant, repeat_settling and recorded_motion. An independent code check confirmed eligibility masking. Removing earlier simulated examples from lookup cannot undo their origin or retrain the earlier actors. This is a development comparison. The isolated Desk lookup is the cleanest chronological reference here. These comparisons cannot establish independent transfer to a real installation.

## When every earlier movement is different

[Exploratory plan](SUPPORT.md) and [measurements](support.json.gz). Add one candidate predicting continuation of the latest observed motion. Give it the mass of one neighbor at squared distance .25. Recompute the original prediction to tolerance at every query. Each entry below is the first-five error averaged as above. Isolated includes the extra candidate and only the current source's examples.

| Data | Distance | Original | With continuation | With zero | Isolated |
|---|---|---:|---:|---:|---:|
| First simulated drop | Relative | 37.108 | 6.042 | 7.235 | 3.444 |
| First Desk | Relative | 11.395 | 9.902 | 10.187 | 7.059 |
| First Desk | Absolute | 7.718 | 6.638 | 7.047 | 7.197 |
| Later Desk | Relative | 1.391 | 1.456 | 1.473 | 1.418 |
| Later Desk | Absolute | 1.255 | 1.575 | 1.942 | 1.581 |

On the very first recorded Desk trigger, the relative version still placed 73.5% of its weight on table motion and predicted −89.3 wrist counts. Absolute distance with continuation predicted −.65. Later the absolute version's largest early movement error increased from 2.464 to 3.032. The intervention did not improve both first and later behavior. In the support archive worst denotes maximum early movement error. In the main archive it is the smallest advantage of shared over the named comparator after removing any one movement.

Keep motion scale available when deciding whether to reuse an example. The first-query failure arose before the arm had time to show its response. Test learning a prediction of the error of reuse against a simple fallback from earlier completed predictions. Measure the consequences for movement before crediting transfer. No hardware or deployment changes.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/travel_attention.py) · [Tests](../../tests/test_travel_attention.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.travel_attention_score
.venv/bin/python -m scripts.continual.travel_attention_support
.venv/bin/python -m pytest -q tests/test_travel_attention.py
```
