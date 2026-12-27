# CL1752 · Can learning delay substitute for table experience?

**A simple delay model failed. Keeping only the learned shape of response uncertainty recovered a pair on one setup.** On 175109, with its own new camera feedback, the arm reached two powered lifts even with the observer frozen after Ready. Both exceeded 50 mm at every tested timing offset. On 175064 the same model just missed the first lift. The standard player stays unchanged.

[Locked plan](PROTOCOL.md) · [Mechanics and observers](../../scripts/continual/prior_challenge.py) · [Scoring](../../scripts/continual/prior_challenge_score.py) · [Results](results.json.gz) · [Tests](../../tests/test_prior_challenge.py) · [Hashes](files.sha256)

## A matched challenge to the trained estimate

[CL1750](../cl1750_table_observer/PROTOCOL.md) uses [CL1745](../cl1745_ready_credit/README.md)'s preparation update. All observers get 60 common preparation receipts. The same previously practiced rate law issues direct pitch commands with each actor's own encoder feedback. The cold model starts with a generic eight-read impulse and expects independent variation at every lag. During Ready, we replaced only the shape of that uncertainty and kept the total variance constant, then restored the cold covariance during the active movement.

* **Delay** permits one scalar change per joint in the direction of the difference between earlier and later versions of the generic impulse. It preserves total gain. **Gain** uses the impulse itself as its single direction.
* **Learned shape** uses the within-joint covariance from CL952 broad with its trace rescaled to the cold value. It keeps the cold starting mean and active covariance. This is CL1745 cell 0100. It uses no additional motion on the test body.
* **Table** uses all four trained ingredients (1111). **Cold** uses none (0000). Both use ordinary Ready. The two unconditioned priors skip Ready learning. Frozen holds the given estimate fixed during play.

The audit matched CL1750's Python initializations to the earlier factorial controls. The JS code installs the estimated mean and covariance before the observer has a last reading. The freeze hook prevents active updates while commands and feedback continue. In every setup, all four original players had the same preparation and first 17 passive frames. All 64 initial three-tap readouts matched. Every subsequent frozen readout was unchanged. No activation occurred on the four designated table holds. We found no setup identifier in the installed state. The synthetic response enters the mechanical harness separately.

## Same opening, different camera histories

For each of 16 first offers, repeat every comparison on both the cold and table players' recorded camera evidence and expiry times. Verify the owner's commands, encoders and contacts in each reconstruction. The changed motor sees its own subsequent encoder readings. Results after each divergence depend on the prior actor's images. These are two views of the same 16 starts. The additional panel of 20 CL1745 first offers uses its original images. Original cold, table and learned shape commands and scores matched CL1745.

Before any active updates, predict the first five available pitch increments on each film owner's commands. Average absolute count errors within each release then over starts. All 16 and 20 started. Count powers from contact two with paddle speed above 50 mm/s, rise ≥45 mm and arrival before expiry. High uses ≥50 mm. Minima sum per-offer minima over 13 free-flight shifts at 600 Hz within ±10 ms with issued commands fixed. Each pair of entries below gives **cold film / table film**. Nominal scores and high totals agreed on both films. In the last column use the older 20 starts.

| Estimate | Early error | Powers | High | Minimum 45 | Minimum 50 | Old error and powers |
|---|---:|---:|---:|---:|---:|---:|
| Cold | 1.222 / 1.239 | 16 | 15 | 15 / 14 | 15 / 14 | 1.106 and 23 |
| Table | .993 / .973 | 17 | 15 | 15 / 15 | 15 / 15 | .821 and 25 |
| Table prior without Ready | 1.608 / 1.598 | 17 | 17 | 14 / 14 | 14 / 14 | 1.520 and 23 |
| Cold prior without Ready | 1.737 / 1.746 | 16 | 16 | 15 / 15 | 15 / 15 | 1.643 and 23 |
| Delay | 2.031 / 2.049 | 16 | 15 | 15 / 15 | 15 / 15 | 2.275 and 23 |
| Gain | 1.472 / 1.472 | 16 | 15 | 15 / 15 | 15 / 15 | 1.147 and 23 |
| Learned shape | .935 / .922 | 18 | 17 | 17 / 17 | 17 / 17 | .890 and 24 |
| Frozen table | .993 / .973 | 16 | 14 | 14 / 14 | 14 / 14 | .821 and 25 |
| Frozen delay | 2.031 / 2.049 | 16 | 14 | 16 / 16 | 14 / 14 | 2.275 and 25 |

Delay missed the prediction and behavior criteria. It tied cold on every nominal score. Learned shape reduced prediction error by 23.5% and 25.6% relative to cold. Both reductions survived every setup omission. Learned shape reached one lift on 13 offers and two on five versus 12 and four cold. Table reached one on 13 and two on four. Only the unconditioned table prior reached three, once. None reached four or eight. The entire learned shape advantage over cold came on 175109, beginning at the third active command. The entire full table advantage came on 175064, beginning at the second. Neither survives omission. Learned shape also missed that table opening.

Rapid measured / issued pitch turns on cold films were 11 / 6 cold, 9 / 8 table, 12 / 7 delay and 11 / 7 learned shape. On table films the corresponding totals were 9 / 6, 8 / 8, 10 / 7 and 9 / 7. Maximum pitch travel after expiry was 3.966°, 3.887°, 3.987° and 3.889° respectively on either panel. The horizon was 15 available intervals except three on 175082.

## Two selected starts with new feedback

[Post-result plan](EXTENSION.md) · [Coupled replay](../../scripts/continual/prior_challenge_active.py) · [Verification](coupled.json.gz)

We chose the only nominal win of each trained model over cold, then generated new images under learned shape. This checks a specific consequence on inspected releases. There are no independent new launches here. The public importer replayed all 84 decisions across three targeted starts. Corresponding encoder readings, issued actions and nominal contact histories matched the independent mechanical replay.

On **175109** the first two active pitch increments agreed. The third changed as shown. All actors had ample height on the second physical contact, but only the two learned shape trials reached the speed threshold. The table and cold values here use the original CL1750 traces.

| Observer | Third change in counts | Second speed mm/s | Second rise mm | Powered lifts |
|---|---:|---:|---:|---:|
| Cold | 7 / 7 / 5 | 31.95 | 77.26 | 0 |
| Table | 5 / 6 / 3 | 26.94 | 72.63 | 0 |
| [Learned shape](shape-12.json.gz) | 8 / 7 / 6 | 60.49 | 85.49 | 2 |
| [Frozen shape](fixed-12.json.gz) | 8 / 7 / 7 | 64.46 | 86.50 | 2 |

Both earned two on all 13 offsets at both thresholds, using the actual coupled commands on the shifted flights. Both had one rapid turn measured and one issued. Active updating reduced post-expiry travel from .894° to .128° on this example. This pair can be explained by the initial estimate without any within-drop learning. No hardware settling claim follows.

On [175064](shape-7.json.gz), learned shape reached 63.47 mm/s and 44.27 mm rise. It replicated the nominal miss, reaching one lift on five timing offsets and none at 50 mm. Full table reached one on 11 offsets, also none at 50 mm. No single choice recovers both openings.

## A stronger cold control after inspecting errors

[Exploratory plan](BOUNDARY.md) · [Code](../../scripts/continual/prior_challenge_boundary.py) · [Archive](boundary.json.gz)

The symmetric shift raised first-interval error from .486 to .740 counts. Keeping the first coefficient at zero during Ready and distributing the same uncertainty over the other seven removed that initial error. Five-read error fell to 1.064 / 1.072 versus 1.222 / 1.239 for cold. It still missed 175109 and lost an opening on 175136, earning 15 powers on either set of films. Even on the older films, where it predicted better than full table (.792 vs .821), it tied cold with 23. This control fails to explain the advantage.

Retain learned uncertainty as a candidate for independent tests with own images, trained and untrained controls and disjoint launches. The present tests cover initial body estimation on a practiced bounce motor. They establish neither skill acquisition nor retention of table play.

## Reproduction

Use a separate checkout with the plans retained and this study's generated files absent. Run from repository root with the existing Python, Node, C++, OpenCV and EGL environment. The tests can run directly on the published files.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 2 .venv/bin/python -m scripts.continual.prior_challenge_score
for i in 0 1 2 check
do
  taskset -c 2 .venv/bin/python -m scripts.continual.prior_challenge_active "$i"
done
taskset -c 2 .venv/bin/python -m scripts.continual.prior_challenge_boundary
taskset -c 2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_prior_challenge.py
sha256sum -c artifacts/cl1752_prior_challenge/files.sha256
```

Primary generation used 29.92 CPU seconds, targeted coupling and verification 25.26, the extra control 6.02. Including early checks, tests and summaries approximately 74.7 CPU seconds.
