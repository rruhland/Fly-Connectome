# CL1798 · Can the paddle recover its travel between lifts?

**The arm spent travel on every three-lift run. The stricter test failed.** Both shoulder and elbow reached within one count of their command limits on three of three examples from one setup, but just **one of two** on the panel held apart for this check. Of eight triples across all panels, four reached the ball again before expiry. Every one of those four encounters met a descending paddle.

**A possible timing experiment emerged on livelier setups.** None of 30 modeled setups supported a quiet centered repeat in our screen for passive correction of timing errors. In an exploratory follow-up, removing the local velocity slope condition gave quiet integer examples on five of 24 held setups and three of six quick setups. Every example accelerated through the strike and failed to maintain the required speed over ±10 ms. They suggest a use for continuous feedback. The weak surface remains unresolved.

[Plan and prior inspection](PROTOCOL.md) · [Arm replay](../../scripts/continual/cycle_reserve.py) · [Model](../../scripts/continual/cycle_reserve_model.py) · [Scoring](../../scripts/continual/cycle_reserve_score.py) · [Records](results.json.gz) · [Tests](../../tests/test_cycle_reserve.py) · [Hashes](files.sha256)

![Remaining command travel on all eight triples](travel.svg)

## How the apparent repeat ended

The [CL1787](../cl1787_intact_play/README.md) intact ordinary player produced almost level contacts on three drops with one quick arm. On 178410 the ball center met the blade at 36, 38 and 38 mm in the simulation frame. The last preceding shoulder and elbow commands were (−14, −3), (−25, −17) and (−34, −34) counts. The next encounter was 18 mm higher with local paddle speed −129 mm/s. Similar heights can conceal the cost of using more travel at each strike.

Use the original player on each panel. Each has 24 drops. Count consecutive powered lifts from physical contact two, strictly before expiry, with at least 45 mm rise and local speed above 50 mm/s. For the command, measure distance to the stricter of the lower bounds in the activation and reference frames. Count a near-limit case if **both** shoulder and elbow are within one count on the latest completed read strictly before that contact. The last three columns give near-limit cases over powers reached. One count is 0.08789°. These are command positions. The actual paddle can continue to move.

| Development panel | Powers | Consecutive rises ignoring speed | First lift | Second lift | Third lift |
|---|---:|---:|---:|---:|---:|
| [CL1787](../cl1787_intact_play/README.md) intact | 40 | 41 | 0/22 | 1/15 | 3/3 |
| [CL1774](../cl1774_landing_play/README.md) context | 32 | 39 | 0/19 | 2/10 | 1/3 |
| [CL1765](../cl1765_drive_choice/README.md) held | 33 | 36 | 0/21 | 1/10 | 1/2 |

None reached four or eight. All eight triples occurred at .78. On 176524, six and seven counts remained before the third lift, with no further contact. The held sample is small and drawn from a familiar simulator family. The eight runs in the chart were selected by outcome. Neither low headroom nor a control limit alone establishes the cause of a subsequent failure.

The optical cue is earlier. On the first issued public forecast numbered three the same near-limit condition held on **zero of eight**. The controller still had room to change the upcoming motion. This cue is an internal estimate and can be late or absent. [Motor readout](../../scripts/continual/motor_recourse.cjs) keeps the first revised time for the pitch basis. [The rate features](../../scripts/continual/rate_feedback.cjs) clip time at −25 reads, already reached on the two unsuccessful fifth contacts in the first group. Encoder feedback and bounded rates can still change. Compare [CL1767](../cl1767_second_revision/README.md), where adding a second forecast correction lost a repeat.

The audit matched 72 five-axis command tapes over 59 reads each against the pinned earlier evaluations. Independently integrating the actual ordered pitch response and recurring signed disturbance recovered the measured shoulder, elbow and wrist flexion angles within 1.5 × 10⁻¹⁴°. Contact time, height, rise, radius and speed match the earlier films. The power grades at both 45 and 50 mm agree with the original records. The archive supplies the contacts and expiry. No new images, collisions or controller decisions were generated.

## Centered repeat screen

Use the first intact mechanical reference for each group of four CL1787 drops and every CL1765 reference. Test all three materials on each installation regardless of original drop. Repeat pitch commands every 6–9 exchanges at 30 Hz, giving about 49–110 mm of vertical rise. The [CL1532](../cl1532_arrival_skill_alternative/README.md) steady linear model includes the three measured joint response curves and two blade vibration modes per setup. Keep both 34-count position limits, eight counts per step and four counts of step change, including cycle boundaries. Use sampled native phases.

Each cell counts installations reaching the required upward speed for some period and phase. **Point** uses perfect timing. **Window** optimizes the worst sampled speed within ±10 ms. **Slope** instead imposes a centered mean command, pitch within 1° of the settled angle throughout the window and the local slope criterion below. The integer test takes the strongest slope case per installation and law and seeks speed within 2% of demand. Quiet additionally requires zero rapid turns on issued and measured pitch axes, including across the boundary.

| Panel and rebound | Point | Window | Slope | Integer found | Quiet |
|---|---:|---:|---:|---:|---:|
| Six quick, .62 | 0 | 0 | 0 | 0 | 0 |
| Six quick, speed and recoil | 3 | 0 | 0 | 0 | 0 |
| Six quick, .78 | 6 | 5 | 4 | 3 | 0 |
| 24 held, .62 | 0 | 0 | 0 | 0 | 0 |
| 24 held, speed and recoil | 2 | 0 | 0 | 0 | 0 |
| 24 held, .78 | 13 | 8 | 6 | 5 | 0 |

The two missing integer solutions on 178421 and 176523 hit the solver limit. They remain unresolved. The six quick cases were explored beforehand. For .62 the strongest point speed over the held setups attained 75.0% of demand. [CL1706](../cl1706_unequal_flights/README.md) addressed different arms, wider periods and alternating heights.

### What a timing correction requires

Following [Sternad et al.](https://doi.org/10.1103/PhysRevE.63.011902) and [CL1433](../cl1433_bounce_research/README.md), consider a smooth local vertical orbit. Let v = gN/60 be the upward and downward speed for N reads between equal-height impacts. Solve for surface speed u via c = v+u and c(1+e(c)) = 2v. In the [CL1549](../cl1549_impact_law/README.md) combined law, use center recoil and calibrate e to .62 at 2 m/s. This yields e ≈ .732 and u ≈ 152 mm/s at six reads, versus 230 mm/s for constant .62. This law is a sensitivity case. The physical material is unknown.

For time and outgoing speed errors x and w, the next contact shifts by x′ = x+(1+e)w/g. The change of closing speed is e w + a x′ at local blade acceleration a. With k the derivative of c e(c) with respect to c, the new departure error is w′ = ke w + (1+k)a x′. The determinant is ke, trace 1+ke+(1+k)(1+e)a/g. The smallest spectral radius √(ke) occurs between the two accelerations

    −g (1 ± √(ke))² / ((1+k)(1+e)).

Require both neighboring secants of speed, using substep midpoints, to lie in that interval. Omit secants crossing the commanded velocity jump at .96 of a read. This stringent criterion can reject motions with slower error decay. Finite secants on a sampled model cannot establish dynamic stability.

### Why the rapid-turn count matters

[Follow-up](FOLLOWUP.md) · [Calculation](../../scripts/continual/cycle_reserve_limits.py) · [Data](limits.json)

On a six- or seven-read repeating axis, two opposite active reversals force at least one pair of turns within three reads. At 30 Hz a one-count step is below 3°/s and a two-count step exceeds it. To have no rapid issued turns, either all steps are at most one count, or all are at least minus one. Even allowing arbitrary opposite steps and dropping the other limits, maximizing speed over these alternatives reached at most **61.95%** of the easiest .78 demand across all 30 configurations. This is a structural conflict with the count. The count alone cannot distinguish a smooth intended rhythm from vibration. Keep it alongside speed-matched jerk and continuing motion after expiry.

At eight or nine reads, on the held panel, ten setups met .78 point speed and all ten retained it after centering. Requiring tilt within 1° left five. The same five retained speed at an interior phase. Adding both slope constraints left zero, at most 83.5% of demand.

### One test worth pursuing

[Exploratory plan](ACTIVE.md) · [Calculation](../../scripts/continual/cycle_reserve_active.py) · [Records](active.json)

Remove only the two slope bounds from the longer-period feasibility test. Up to three phases per eligible period were tried. All eight eligible installations produced quiet integer examples, all at eight reads, including 12 examples across the five held setups. Every one of 21 quiet examples had **positive** slope on both sides and lost the required speed somewhere within ±10 ms. On the held examples the median minimum was 88.6% of demand. These examples were selected with hindsight, several per installation.

Before further learning, test whether an earlier public flight estimate can shift the delivered speed in the opposite direction to an arrival error. Perturb departure energy separately from observation age, preserve lateral motion and demand that travel, rates and blade vibration recover over multiple encounters in nonlinear simulation. Keep misses, expiry and abrupt turns. Reject a change that only improves timing on the already successful contact. A supported active test would need independently responsive cameras and frozen, reset and wrong-memory comparisons. No evidence here establishes a learned advantage, deployment readiness, real-arm mechanics, angular steering or feasibility of entering a cycle from an ordinary drop.

## Reproduce

Check [hashes](files.sha256) first. Regenerate in a separate copy retaining the Markdown and earlier inputs with the four generated data and chart files absent. Tested with NumPy 2.5.4 and SciPy 1.18.1. Main, decomposition and active screens used 41.64, 10.19 and 4.81 CPU seconds before serialization. Ten tests passed. Runtime changes update dependent hashes.

```sh
sha256sum --check artifacts/cl1798_cycle_reserve/files.sha256
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.cycle_reserve_score
.venv/bin/python -m scripts.continual.cycle_reserve_limits
.venv/bin/python -m scripts.continual.cycle_reserve_active
.venv/bin/python -m scripts.continual.cycle_reserve_plot
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_cycle_reserve.py
```
