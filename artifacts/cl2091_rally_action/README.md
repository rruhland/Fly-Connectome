# CL2091 · A wide return within measured joint travel

**Try the acquired movement in a responsive development match.** Across 225 archived wide approaches, [the supported read](support.json) earned 208 legal returns vs 181. It preserved every nominal win and all 164 prior three-height wins. The three CL2077 histories include overlapping starts. Using one example per exact public prefix there gives 111/120 vs 98, including ten of ten early approaches vs seven.

**Selection was retrospective.** The support rule was proposed after the new movement displaced two returns on CL2077. These are familiar local opportunities that a changed player might never reach. The added online updates changed every CL2077 movement and no award. Preserve the inherited learning and freeze these two new readouts. Full recovery, opponent replies and the effect on median rally length remain untested here.

| Historical wide approaches | Prior | Acquired frozen | With support | Early with support vs prior | Stable with support vs prior |
|---|---:|---:|---:|---:|---:|
| CL2028 carry | 21/28 | 25 | 25 | 5 vs 4 | 25 vs 18 |
| CL2071 carry | 37/44 | 41 | 41 | 6 vs 6 | 39 vs 31 |
| CL2077 carry | 40/48 | 44 | 45 | 8 vs 6 | 44 vs 37 |
| CL2077 frozen | 36/46 | 41 | 41 | 8 vs 6 | 41 vs 33 |
| CL2077 reference | 47/59 | 55 | 56 | 8 vs 6 | 55 vs 45 |
| Total | 181/225 | 206 | 208 | 35 vs 28 | 204 vs 164 |

Early means the second or third return opportunity in the initial exchange. Stable means legal at nominal and both one-millimetre height offsets. Each row uses the former controller's first four writes. The final column uses the complete recorded comparator through departure.

## Where experience helped

Across CL2077, [the locked delayed read](summary.json) obtained 140/153 with each of three controls. Carrying new optical and inverse updates, freezing both at the prior, and resetting both each match gave the same 19 new wins, two losses and 138 three-height wins. The updated version also had four negative clearance samples, worst −1.42 mm on the recovered shot in frozen game 15. Neither control did. On the 261 wide and rejoin windows, [the additional histories](reissue.json) supplied 243 optical lessons and 6,333 encoder transitions, including 1,310 after losses. These corrections did not improve legal outcomes. The acquired movement accounts for the observed advantage.

Both losses were complete misses on former wins late in long games, carry 5 leg 33 and reference 14 leg 25. At the [new addresses](effects.json), the median cost over 20 nearby earlier training fits was 135.5 and 72.8, compared with 2.42 on newly successful shots and 1.33 on retained wins. A simple speed screen missed one of the displaced wins. We therefore tested one [retrospective support rule](SUPPORT.md). Keep the original movement when this median exceeds the upper boxplot fence on log(1 + cost) over the CL2017 training family. The two thresholds from practice are 21.20 and 126.18 in original cost units. Twelve of 225 approaches stayed with the original, including both displaced wins. The new movement crossed 19 of the 30 previous wide faults in CL2077, with the same total number of contacts as before.

## Motion and opponent pressure

Over all 225 approaches the supported player had a minimum sampled gap of 1.92 mm in 81,389 states, with eleven early terminations. The previous player had three negative samples on one older shot. At the common 60 Hz pre-contact window measured RMS speed rose 1.73→1.76 rad/s, normalized jerk fell 910→867 s⁻², and rapid measured reversals rose 2.31→2.55/s. Issued normalized jerk fell 689→635. On sparse held joint commands below .001, mean movement rose 3.60→5.03 mrad per joint-read with 50 and 48 such opportunities. [Post-contact drift](effects.json) is also recorded for the original three overlay controls. Many more whole-arm quiet intervals occur on these local movements while the comparator may be recovering. That exposure difference prevents a recovery comparison.

On CL2077 legal returns, median forward speed rose 2.94→3.25 m/s and median landing depth .57→.66 m. Median contact radius fell 25.8→17.5 mm. The middle 80% landing width **narrowed from .80 to .54 m**. Check responsive opponent coverage, lateral variation, substitutions, recovery, rapid reversals and held movement before any promotion. These simulations do not show physical benefit.

## Why change the motion?

The [audit](audit.json) found 66 post-opening faults in 523 attempts across the three CL2077 histories. Thirty were wide, including six of eight losses on the second and third shots of the first exchange. Thirteen were on rejoins and nine on waits. Exact public observation prefixes through four reads into the motion give 405 different histories, including 120 wide approaches. Six repeated early wide losses represent three distinct prefixes. This is a local comparison on previously observed games.

On CL2082, both wide wins lost by its measured student had bad forward speed despite being more centered. Relative to the measured 98.5th percentile of signed CL2017 joint increments, travel to the intended posture four reads before contact demanded 1.52 times the available speed at the median on these two losses and 1.29 on retained awards. A ratio above one alone cannot identify a bad shot. Even 43 of 56 retained awards exceeded it. [Protocol](PROTOCOL.md)

The [practice fit](../../scripts/continual/rally_action91_fit.py) uses two optical arm configurations, folding lateral reversals around the roll angle of the earlier rotary fit. A robust central pose and rate come from successful measured CL2017 trajectories. Native contact times truncate these practice trajectories. Offline finite differences of the TT1065 optical arm with the CL159 offset then fit a posture, speed and timing to 13,320 perturbed inputs. The cost penalizes position and launch error, approximate clearance and excess travel to turn into that speed. The measured travel penalty allows different signed speeds, leverages the measured carry of each moving joint, and checks both three reads and about one and a half reads of reserve. The fit also encourages a forward exit of at least 2.82 m/s. No backpropagation.

At each enabled read, [the public actor](../../scripts/continual/rally_action91.py) uses one local regression to issue five continuous joint rates from the measured posture, velocity and observed incoming flight. No runtime optimizer, simulator state or future cue. It retains the inherited support from CL2059. The CL909 optical forecast and the CL2082 lag estimate trained on CL2017 optionally continue learning from prior archived wide and rejoin observation windows. Each lesson sees the public cue through 46 observations, end of stream or recovery, whichever comes first. Histories reset once per panel unless a control explicitly resets each match. The changed trajectory itself never supplies a later lesson in this cut comparison. No estimate of the effect of on-policy practice.

## Development

All 151 CL2028 and CL2071 carry opportunities in the two inherited branches, pending revisions included. The primary cue and four-read combination scored 124 vs 119, with ten saves and five losses. Suppressing both new updates scored 124. On rejoins, 58 vs 61 with 14 negative clearance samples. Reject. One early-ended rejoin had no local approach record under either version of the new two-read motor. The native wrapper's boolean hit field interprets its missing value as true. The score omits this from witnessed contacts and retains the failed legal result.

On wides alone the cue and revision combination earned 66 vs 58, saving nine and losing one on the second shot. Its planned control, keeping the first four actual writes, earned 66 with eight gains and no former win lost. This included one of two early faults. It also preserved at least 12 mm of local sampled clearance. We selected the latter after observing development outcomes. The original development comparator ended commands at the read of first contact. Its hit and legal classifications all matched the archived games. [Development protocol](DRIVE.md) · [Results](scores.json) · [Movements](develop.json.gz)

## Historical checks

[Transfer protocol](TRANSFER.md) · [Witness](witness.json) · [Correction](REISSUE.md). The first transfer attempt stopped on a discrepancy at CL2077 reference game 17, point 0, leg 5. First contact on the last substep of a control read did not end blade influence on departure. Removing subsequent commands changed lateral exit speed from −1.437 to −1.392 m/s and turned a recorded loss into a local award. The complete archived writes matched all 59 reference observations. We reissued the entire transfer protocol with full archived commands through 46 reads or the end of the recorded game. Only the comparator changed. Use writes through separation in any subsequent study.

The candidates continue the learned movement through 46 writes or earlier native termination. The comparator may have begun recovery during that period. Clearance uses a separate 480 Hz shadow replay through the same limit. Motion comparisons end before the first impact among all paired roles, and post-contact hold measures have different amounts of exposure. Shifted grades reuse the same actions at vertical offsets of ±1 mm. No new starts or full responsive continuations. No change to the standard motor, hardware, launcher, cameras, opponents or settings.

The reference denominator printed as 57 in earlier protocol notes was a counting error. The archived witness includes 59, matching the full census and the regenerated movements. All 59 are included throughout. Reissue from the public histories verified 40,446 command vectors on 912 candidate movements, including 20,436 on CL2077. The support check reissued 10,150 selected vectors using exact previously evaluated actions.

## Optional integration

Use [rally_action91_live](../../scripts/continual/rally_action91_live.py) around the held-high CL2077 carry player. The ordinary learner, original movement until the revision, and recovery remain active. Load the prior once with `wide_skill = live.load(files)` and instantiate `live.extend(rival_balance76.extend(rival_renew71.Controller))` with the additional `wide_skill` keyword. [The adapter test](adapter.json) covered 21,432 recorded reads over the 24 carry histories, including 961 matched active commands on every one of the 48 wide approaches. The adapter selected the acquired motion 45 times. Original event requests, overhead inputs and branch traces agreed. This checks the hook on historical observations only.

[Acquisition](acquired.json) · [Coverage diagnostic](DIAGNOSTIC.md) · [Transfer movements](transfer.json.gz) · [Support evidence](supported.json.gz) · [Adapter plan](ADAPTER.md) · [Tests](../../tests/test_rally_action91.py) · [Checksums](files.sha256)

## Reproduction

Run in a separate checkout with the earlier archives and the seven protocol Markdown files preserved and generated CL2091 results absent. Use the CL1725 simulation environment. Costs across twelve retained stages total 315.95 CPU seconds at report time. Timed shell invocations, including nine tests and the interrupted first traversal and retries, totaled 436.67 CPU seconds. This excludes exploratory inspection and hashes. No charge data available.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
for stage in audit fit trial score witness transfer report effects reissue support decision adapter
do
    taskset -c 1 .venv/bin/python -m scripts.continual.rally_action91_"$stage" || exit 1
done
taskset -c 1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rally_action91.py
```
