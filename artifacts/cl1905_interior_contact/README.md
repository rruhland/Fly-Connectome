# CL1905 · Three interior saves, before the opponent's reply was visible

**Keep the existing player.** With advance knowledge, a forward reach converted two complete misses and one failed touch on the [shared CL1790 trajectories](../cl1897_rally_sensitivity/README.md). Each of the three solutions passed 21 heights continuously and again with rounded commands when delayed to its last reliable read. Applying the same choice of posture to every follow-up displaced 16 of 22 earlier wins. Changing just the requested lateral target of the simulated opponent produced three physically different replies with the same public history through the decision. All three defeated the informed movements.

![Last tested robust selection, previous award and first different public observation under opposite targets](timing.svg)

[Plan](PROTOCOL.md) · [Recovery cuts](early.npz) · [Solver](SOLVER.md) · [Trials](trials.json.gz) · [Scores](results.json) · [Checksums](files.sha256)

## Reach before the cue

Every follow-up on the nine shared trajectories, 31 in total. Replay from serve matched all original joint and event histories and every [CL1837](../cl1837_after_bounce/README.md) cue state. Following [CL1115](../cl1115_recovery_clock/README.md), begin four reads after recovery starts. Advance the isolated arm with native limits and clearance checks while holding the previous flight and opponent fixed. Join that arm to the same incoming shot at the cue. Original recovery matched to 2.3 × 10⁻¹⁶ rad. The [offline teacher](../../scripts/continual/interior_contact.py) uses the future nominal flight, CL939 spatial fitting and the CL907 speed envelope. It changes which side of the base the arm reaches toward. No future information enters a deployed player.

| Lowest modeled cost | Nominal legal | Prior wins lost | Interior at all three heights | New interior saves |
|---|---:|---:|---:|---:|
| Original | 22 | 0 | 12 | 0 |
| Early front | 10 | 16 | 7 | 3 |
| Early back | 19 | 3 | 13 | 0 |
| Cue front | 0 | 22 | 0 | 0 |
| Cue back | 18 | 4 | 13 | 0 |

Interior requires an actual legal landing with the first paddle contact within 50 mm of center at nominal and both ±1 mm incoming perturbations before table bounce. Allowing up to two additional targets per family gave no further interior rescues. Actual nominal radii on 2/7, 4/3 and 8/3 were 7, 15 and 21 mm, with contact at longitudinal coordinates −1.236, −1.339 and −1.366 m. All three landed at every one of 21 heights, with 21, 19 and 21 successes when rounded at the initial timing. A fourth nominal save on 3/5 reached 53 mm and fell from 21 to 12 landings when rounded. On 20/2 the forward stroke struck only 8 mm off center yet departed at just 2.62 m/s forward and 2.20 m/s upward and failed. Centering alone was insufficient.

On matched recovery and approach windows of 3,136 intervals, original vs early front measured RMS speed was 1.006 vs 1.104 rad/s, rapid turns per second 3.65 vs 1.84 and jerk per speed 989 vs 811 per second squared. Issued rapid turns zero both, jerk per speed 991 vs 223. This comparison excludes the later catch-up variants.

## Latest public decision

[Delay plan](DEADLINE.md) · [Delayed movements](clock.json.gz) · [Pan check](PAN.md) · [Dense checks](pan.json.gz) · [Opposite target plan](COUNTERFACTUAL.md) · [Responsive exchanges](exchange.json.gz)

Zero-based read within the point. Delay the first departure from the old movement one read at a time, then pursue the teacher's reference with each rate clipped to .8. First test three heights, then all 21 from the latest sparse pass backward until all pass. The pan-only column permits all other axes to start with full future information and tests three heights. Times describe this correction rule only.

| Start / follow-up | Last 3-height pass | Last 21-height pass | Pan only | Prior award | First difference | First inward |
|---|---:|---:|---:|---:|---:|---:|
| 2 / 7 | 781 | 774 | 798 | 793 | 796 | 800 |
| 4 / 3 | 345 | 345 | 353 | 351 | 362 | 362 |
| 8 / 3 | 337 | 337 | 346 | 345 | 352 | 352 |

Read 781 on 2/7 passed only 11 of 21 continuous heights. Even within the sparse pass set, 775–779 failed before 780–781 succeeded. The final dense choices each passed all 21 again after goal rounding. Delaying pan alone until the first inward packet lost all three. Delaying flex alone preserved all three. On 2/7 the two histories became distinguishable two reads before the last successful pan-only choice, while the other axes still needed earlier assistance.

The complete native exchanges from serve through the immediate award used the last **three-height** movement. All three nominal rescues kept the previous award, opponent contact and incoming bounce exactly. Asking the physical partner for the opposite side on that one reply left every public input unchanged through choice. The lateral bounces changed from +98 to −207, +155 to −126 and −93 to +116 mm. No altered reply touched the blade. The first public differences followed the dense deadline by 367, 283 and 250 ms. At the last sparse choices all three visible balls were still moving away. Even using outgoing lateral velocity as a sign prediction matches only two original directions and reverses its answer on none of the paired alternatives. No deterministic choice from that prefix can distinguish those alternatives. This does not establish their natural frequency or rule out a common movement. Next test earlier shared preparation compatible with both pan directions and retain the historical wins. No later rally credit, learning, hardware or readiness claim.

## Reproduction

At ffc97ba5a plus these files, verify the manifest and tests. To regenerate, use a separate checkout retaining only the five plans in this artifact folder. Timing fields change hashes. About 340.50 CPU seconds for the eight commands below including six tests, excluding short inspections.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1905_interior_contact/files.sha256
# Regeneration only
for part in capture native deadline exchange score pan chart
do
  taskset -c 2 .venv/bin/python -m "scripts.continual.interior_contact_$part"
done
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_interior_contact.py
```
