# CL1656 · The second departure sets up the third hit

[Plan](PROTOCOL.md) · [Delayed forks](../../scripts/continual/delayed_reach.py) · [Witnesses](results.json.gz) · [Compatible prefixes](../../scripts/continual/delayed_reach_score.py) · [Counts](summary.json) · [Geometry plan](GEOMETRY.md) · [Calculation](../../scripts/continual/delayed_reach_geometry.py) · [Bounds](geometry.json) · [Tests](../../tests/test_delayed_reach.py) · [Hashes](files.sha256)

**On all ten releases that missed the disk at contact three, changing pitch after contact two was already too late.** With the actual outgoing ball fixed and the other two axes unchanged, a relaxed calculation puts the ball at least 80.0–118.6 mm from the center at any possible third crossing, depending on the release. The disk radius is 76 mm. In eight cases a different earlier pitch motion scored the pair.

The ten other lost pairs reached the paddle but left it with too little vertical speed. Five of these had a scoring alternative, only one with contact two already fixed. This is a hindsight feasibility study on the [CL1652 carry histories](../cl1652_gap_transfer/README.md). The search knows the mechanics, future image ages and stop time. It cannot measure a controller's performance on changed observations.

## How late can a different motion still work?

Of 24 releases, 165214 and 165215 never activated. No alternative found a second contact on 165211. The remaining 21 all scored the first powered lift at physical contact two. The original had one powered pair on 165219. Count consecutive hits with upward speed above 50 mm/s, rise at least 45 mm and impact strictly before the recorded stop. The clock for zero is the first 30 Hz command read at or after the original second contact.

| Earliest permitted change | .62 pairs / 12 | .78 pairs / 9 | At least three powered | At least four |
|---|---:|---:|---:|---:|
| Activation | 5 | 9 | 3 | 1 |
| First read at or after contact one | 5 | 8 | 3 | 1 |
| Four reads before zero | 1 | 5 | 1 | 1 |
| Two or one before zero | 1 | 1 | 0 | 0 |
| Zero through three later | 1 | 1 | 0 | 0 |
| Four later | 0 | 1 | 0 | 0 |
| First recorded renewal | 0 | 1 | 0 | 0 |

The original always remains an option. Every best branch kept all prior wins. The new triples were 165230 and 165231, with four on 165219. A branch found from an earlier search can match a longer prefix. Count it at every compatible cut, testing the actual first changed write. For instance, a search from 500 ms on 165212 first changed its shoulder at 567 ms. It raised the third lift at 678 ms from 192 to 218 mm/s and rise from 41.30 to 45.32 mm. The searches launched at those later cuts missed this solution. Counts indicate demonstrated opportunities and can underestimate what a better search would find.

All 21 first recorded renewals followed the third contact or outside crossing by 3–55 ms. The existing player already uses other earlier signals, including a change to its follow motion. A motor that waits specifically for renewal cannot change these departures. All ten outside crossings preceded expiry.

## Which change worked?

* **.78, eight new pairs.** Median absolute outgoing y speed after contact two fell from 290 to 67 mm/s in the activation witnesses. Median second rise fell from 111.1 to 100.0 mm. The hurdle was retaining the ball over the disk. Five of these eight witnesses earned the third lift with less than 5 mm excess rise.
* **.62, five new pairs.** Median second rise fell from 67.8 to 50.2 mm while median third lift rose from 163 to 367 mm/s. Third rises were just 45.4–46.0 mm. The earlier motion could trade height for another lift. Two additional .62 misses were geometrically excluded after contact two. No .62 triple was found.
* **Energy scale.** Across the ten underpowered .62 third contacts, launch vertical speeds were 491–908 mm/s. Ideal ballistic rise of 45 mm needs 940 mm/s. At fixed incoming speed and a flat blade, divide the shortfall by 1.62 to get an equivalent additional blade speed of 19–277 mm/s, median 83. This estimate omits tilt, tangential impulse and discrete timing. [CL1537](../cl1537_arrival_skill_lever/README.md) found a periodic vertical deficit at .62. These marginal finite pairs draw on an energetic initial fall and give no evidence of a sustained cycle.

The search changes multiple commands simultaneously. The contrasts describe successful branches and do not identify a unique causal feature. A useful early test is whether public signals can select the second departure and preserve its first score across drops. Test at 50 mm as well because the new low-rebound pairs have little margin.

## Checks and scope

Reconstruct complete prehistory before replaying the public CL1294 sliding law. Maximum unmodified contact-field error was 2.32e-13 or less and measured joint error below 1.3e-14 degrees. Instrumentation records velocity and outside crossings. All selected alternatives reproduced exactly on the uninstrumented simulator. For each cut the search used 12 rounds of 96 candidates, up to ten retained parents, with shared and independent rate changes and coordinated reversals. Across 233 cuts this scored 268,416 candidates including repeats. Verify the recorded origin, integer pitch, rate, rate change, braking, age, pan, roll and hold constraints separately. After a changed action the recorded permission path is hypothetical. Neither motion quality nor sensor robustness was optimized.

The additional geometry check propagates a superset of pitch histories starting at zero. It bounds each command independently by travel and reachable speed using recorded acceleration and image-age caps. It discards braking dependencies. Linear joint response retains signed contributions from each write to later samples, with prior ringing fixed and possible new ringing bounded at peak amplitude. Bound rigid center motion by a first-order expansion of each link plus half its length times squared cumulative angle uncertainty. Propagate the height terms through the two linear flex modes, retaining cancellation of the same command's effects. Bound normal change by the terminal rotation and the tilt map's normalization factor.

For the original outgoing ball, retain every native instant where a positive-to-negative plane crossing remains possible, allowing equality at expiry and a 1e-7 m numerical allowance. Flex along the normal drops out of the in-plane separation. If the center-to-ball horizontal separation is at least H, absolute vertical separation at most Z and normal inclination at most θ, the in-plane radius is at least H cos θ − Z sin θ, clipped at zero. On 165210 the single box only gave 74.2 mm. Splitting each pitch coordinate at the midpoint read into two integer ranges and taking the minimum over all eight combinations tightened it to 80.0 mm. All eleven actual touches remained enclosed. All 21 nominal radii reproduced within 1.2e-15 m. These are floating-point enclosures for these simulated parameters and axes. Different steering, timing, dynamics or earlier interventions could change the conclusion.

## Reproduction

In a disposable copy remove the three generated JSON outputs first. The final search took 65.2 CPU seconds, geometry 3.4 s, summary 1.2 s and six tests 2.2 s. Including the initial capture check, an identical search under a corrected script name, geometry refinements and earlier tests, total work was approximately 180 CPU seconds on one core. Embedded timings vary.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
sha256sum --check artifacts/cl1656_late_authority/files.sha256
.venv/bin/python -m scripts.continual.delayed_reach
.venv/bin/python -m scripts.continual.delayed_reach_geometry
.venv/bin/python -m scripts.continual.delayed_reach_score
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_delayed_reach.py
```
