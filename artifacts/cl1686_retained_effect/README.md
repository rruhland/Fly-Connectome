# CL1686 · Can choosing which lessons to keep buy another bounce?

**No additional repeats were available in these retention tests.** Even with hindsight, choosing which movements or movement phases trained the existing joint-response observer could at most add one first lift to the 60 powered hits on 48 development films. Every class of retention choices topped out at 16 drops with a repeat and one with a third powered hit. One well-excited earlier movement per setup at a time sufficed to match all 48 scores from accumulating every lesson.

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/retained_effect.py) · [Cached films](film.json.gz) · [Experiment](../../scripts/continual/retained_effect_screen.py) · [Results](results.json.gz) · [Tests](../../tests/test_retained_effect.py)

## What was learned

On each [CL1680](../cl1680_shared_opening/README.md) and [CL1684](../cl1684_opening_replication/README.md) carried film, retain the shared opening and public revision. The direct joint motor updates its response from the actual commands and quantized encoder changes, starting from table-derived knowledge with existing bounce practice. Fit a second estimate from just this movement starting at the original prior. For the next drop keep the single previous movement with lowest summed posterior variance for the three response quantities used in control. These are the sums of the first three taps for each joint. This precision score values excitation through the issued commands. It cannot measure systematic model error. No reward, simulation state or hidden identity goes into the choice.

Count consecutive impacts starting at physical impact two strictly before expiry, upward speed above 50 mm/s and rise ≥45 mm. Each column labeled 40 or 50 changes that rise threshold in mm. Timing is the sum of each drop's minimum with −10, zero and +10 ms ballistic shifts, on unchanged commands. Turns count rapid reversals on the same full active intervals across the five issued and measured axes. Motion entries and counts on each panel appear in the saved results.

| Memory | CL1680 / CL1684 | ≥1 / ≥2 / ≥3 | 40 / 50 | Timing | Turns issued / measured |
|---|---:|---:|---:|---:|---:|
| All movements | 31 / 29 | 43 / 16 / 1 | 61 / 55 | 52 | 37 / 26 |
| Lowest variance | 31 / 29 | 43 / 16 / 1 | 61 / 55 | 52 | 35 / 25 |
| Highest variance | 31 / 27 | 42 / 15 / 1 | 60 / 54 | 52 | 36 / 26 |
| First | 30 / 29 | 42 / 16 / 1 | 61 / 55 | 52 | 37 / 22 |
| Last | 31 / 28 | 42 / 16 / 1 | 61 / 55 | 52 | 36 / 27 |
| Lowest variance, shoulder and elbow exchanged | 29 / 26 | 40 / 14 / 1 | 57 / 50 | 51 | 35 / 22 |
| Reset every drop | 28 / 28 | 39 / 16 / 1 | 59 / 55 | 53 | 42 / 29 |
| Fixed prior | 29 / 27 | 39 / 16 / 1 | 57 / 55 | 51 | 39 / 23 |

The single retained estimate changed 23 command histories vs full accumulation with no score changes. Both gained five first hits over reset and lost one on 168411. Both scored 10, 9, 11, 12, 11, 7 in offer order, including the change on offer three and restoration on five. Reset scored 10, 9, 10, 12, 9, 6. All first offers matched reset. The median was one, no fours or eights. Inactive drops 167815 and 168415 scored zero. No held-ball controls were replayed. Median measured speed was 16.94 vs 17.00°/s for single vs full, median measured jerk per speed 505.85 vs 502.78, peak travel on holding 2.96° each.

## Where retention conflicts with later play

Each branch follows its own executed movements and corresponding encoder feedback. The next film always begins with the original physical state and camera history. At each boundary the cumulative tree can either keep its old estimate or learn from this movement. The one-slot tree can either keep its old lesson or replace it with this movement alone. All 32 paths per setup in each tree were graded. For both, only seven drops had any variation in nominal scores. Only 168424 varied in repeat status, and accumulation already scored two. The sole possible extra hit was the lost first lift on 168411.

[Phase protocol](PHASE.md) · [Phase experiment](../../scripts/continual/retained_effect_phase.py) · [Phase data](phase.json.gz)

In a follow-up, enumerate all 3,125 sequences per setup of five possible writes after each movement. Retain nothing new, everything, just encoder labels before revision, just labels from revision until stopping, or just labels observed during the stop. The eight command lags cross phase boundaries. The same seven offers varied, with the same limits. Always writing the revised phase matched all nominal scores and increased the timing sum to 53. Writing only the early phase earned 59, the tail 57. The automatic minimum-variance phase choice picked revised on 37 of 40 boundaries and early on three. It tied revised on hits and timing.

The conflict in CL1684 setup 2 exposes a reason to distinguish what the learner remembers from when it uses that knowledge. On weak 168421, accumulation earned one hit and reset none. On restored 168424, accumulation earned two but only one with free flight advanced 10 ms. Reset kept two on all three timings. Across the 32 paths of either whole-movement tree, only discarding every lesson gave the latter timing result. Across the 3,125 phase histories, 18 kept that pair across all three timings. **Zero of those 18 also saved 168421.** The two desired results refer to the same history through both drops. The weak lift itself also failed the timing and 50 mm checks.

## Reading memory at the right instant

[Read protocol](READ.md) · [Dual observer](../../scripts/continual/retained_effect_gate.py) · [Read data](read.json.gz)

A second follow-up learns continuously with two observers, one cumulative and one starting each drop from the prior. Both process the actual selected command sequence. At the [two-point rise](../cl1683_early_material/README.md), read the cumulative response for weak balls and the current-drop response for lively ones. The cue classified 43/46 correctly. Both critical offers were correctly classified. The cue arrived four reads after activation on 168421 and six on 168424. Cumulative and reset commands had already diverged after one and two reads respectively.

Starting with accumulated knowledge and then using this public rule changed 19 histories but kept every nominal carry score. Rapid measured turns rose from 26 to 27. Inverting the assignment or delaying the switch until public revision also matched every nominal carry score. Starting from the current-drop response reproduced every nominal reset score. Only giving the revision band at activation, an unavailable diagnostic, achieved both desired results. It also recovered 168411 for 61 hits and still just 16 repeats, with 29 rapid measured turns. No promotion. Test a different way to change the motion while the relevant information is available before investing in more whole-movement retention rules.

## Scope and reproduction

This is simulation on previously studied films. The two follow-ups were designed after reviewing earlier results here. The upper bounds cover only the tested writes and motor with borrowed camera marks, mechanical starting states and deadlines. They say nothing definitive about a new motion representation or fully coupled vision. All original commands and contacts were reproduced, contact tolerance 1e−7. The end of 168430 is still active. Its loader uses the true final image age and the film horizon as cutoff. Hold travel is diagnostic, extending the last reference as needed for 500 ms on 167813, 168404 and 168430. The extension contributes no learning. No hardware, permission or deployment changes.

Use an output-free copy of this directory with Markdown retained and historical inputs intact. The last two scripts verify the original input hashes, which include process time. To rerun them independently use the committed earlier gzip files. Run from the repository root.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.retained_effect_film
.venv/bin/python -m scripts.continual.retained_effect_screen
# In separate copies retain all original inputs and remove only the target output.
.venv/bin/python -m scripts.continual.retained_effect_phase
.venv/bin/python -m scripts.continual.retained_effect_gate
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_retained_effect.py
```

Recorded CPU seconds were 27.16 for the films, 5.66 for whole movements, 20.10 for phases and 3.89 for dual reads. Seven tests passed in 2.38 CPU seconds including startup. A first reconstruction before adding the unexpired loader used 25.34 CPU seconds and yielded identical mechanical rows. Initial read checks stopped on C++ line wrapping and then a camera frame index offset. About 110 CPU seconds overall including these and inspections. Historical film generation excluded.
