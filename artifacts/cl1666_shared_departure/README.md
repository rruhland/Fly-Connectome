# CL1666 · How much uncertainty can one opening absorb?

[Protocol](PROTOCOL.md) · [Search](../../scripts/continual/shared_departure.py) · [Selected motions](search.json.gz) · [Independent replay](../../scripts/continual/shared_departure_audit.py) · [Audit](audit.json.gz) · [Joint stress](JOINT.md) · [Timing test](GENTLE.md) · [Joint search](../../scripts/continual/shared_departure_joint.py) · [Joint results](joint.json.gz) · [Spans](span.json.gz) · [Tests](../../tests/test_shared_departure.py) · [Hashes](files.sha256)

**One motion per release could accommodate unknown gentle spin and considerable timing variation on the livelier surface.** Seven of ten activated .78 releases had a pair with spare lift, height, radius and time across 132 conditions each. The shared motion never gets the sign or a new cue. Large spin and weak rebound remain major constraints.

These are public development simulations using hindsight. Each release has its own pitch motion chosen with exact knowledge of the rest of the launch and the recorded permission clock. No learner selected it. A controller would have to recognize the situation, generate the action from available evidence and still see the ball after moving. No inference about how much spin real releases have, real arm performance or safety.

## First search with a shared sequence

Use all 22 activated [CL1652 carry](../cl1652_gap_transfer/README.md) histories. Keep 165214 and 165215 inactive. Use the [CL1656](../cl1656_late_authority/README.md) physical prefixes and sliding law including flex, rotation, friction and shoulder vibration. Freeze all five commands through permission, then allow integer pitch changes with both 34-count limits, step, acceleration, braking and image-age caps, holding at the same stop. Keep pan and roll unchanged. Compare the native arm with one shifted 20% toward exchanged shoulder and elbow lag shapes, preserving each final gain.

The free first contact leads to the first powered opportunity at contact two. A pair needs successive lifts above 50 mm/s and rises at least 45 mm at contacts two and three, both strictly before the recorded stop. **With margin** requires above 75 mm/s, at least 50 mm rise, radius at most 71 mm on a 76 mm disk and one read left, at each counted hit.

Search on three x-spin anchors per release crossed with both arms. All other spin components stay fixed. The **Near** motion assumes a privileged estimate equal to the recorded spin and trains against offsets −3, 0 and +3 rad/s. **Gentle** uses −5, 0 and +5 regardless of actual spin. **Both** uses both signs of the actual magnitude plus zero. Freeze, then check every intervening integer offset for Near and every intervening integer spin for the others, including exact endpoints. Passing a grid does not certify the gaps.

Each cell gives releases earning **at least one / at least two** across the full grid and both arms. Exact is the earlier CL1656 movement optimized on the actual spin and native response. Carry is the recorded movement, with no new feedback.

| Spin grid | Carry | Exact | New shared | Shared with margin | Shared pairs .62 / .78 |
|---|---:|---:|---:|---:|---:|
| Near | 19 / 0 | 10 / 2 | 21 / 9 | 12 / 6 | 1 / 8 |
| Gentle | 18 / 5 | 14 / 1 | 22 / 7 | 11 / 7 | 0 / 7 |
| Both | 9 / 0 | 5 / 0 | 16 / 2 | 4 / 1 | 0 / 2 |

Near found ten pairs at the three anchors. One failed between them. Of the nine survivors only 165206 had .62 restitution and that pair lost power under a recoil stress. Both earned its two pairs on 165203 and 165204. At the actual spin, instant start and original arm, carry scored 22 total hits. Exact scored 39, Near 35, Gentle 24 and Both 26. Displaced hits relative to carry were 0, 0, 2 and 1 respectively. These nominal totals include hits beyond a pair.

## Does learning the sign after contact suffice?

[CL1491](../cl1491_spin_pair/README.md) had indistinguishable processed pre-impact histories under reversed spin. [CL1495](../cl1495_common_opening/README.md) found little benefit to branching after an upward cue. Here take an optimistic cue. On the selected Both opening, find the first read delivering a recorded side or wrist ball mark stamped strictly after the latest first contact among all six conditions. These reads occurred 3–68 ms after that contact, median 29 ms. Grant perfect identification of the negative, zero or positive anchor. Require the same continuation across the two arm responses within each spin. Compare a shared continuation chosen from the identical proposal pool.

With either this cue or two reads of added delay, a single continuation retained 16 first scores and two pairs across all six conditions. Choosing separately by spin kept 16 firsts and yielded three pairs. Only 165210 gained one. At both cues, 165203 and 165204 met the pair margins after branching. Omitting zero did not change the ordinary counts. This split tests three points only. The selected opening was optimized for a common movement and fixed before this test. Another opening might offer better options after a cue.

## Delayed activation and shoulder uncertainty

[CL1657](../cl1657_peer_motion/README.md) reported a three-count shoulder return during nearly unchanged commands. At the existing vibration trigger, perturb the shoulder by a triangular excursion with either polarity relative to the previous travel, reaching about three counts at two reads and returning to zero by five. A stop or reversal after at least four counts of travel can trigger the waveform. Some trajectories may avoid this disturbance. It is a synthetic stress, with no claim of a fitted recoil law. Also hold the first active pitch rate at zero, delay subsequent rates by one read, truncate at expiry and reapply caps. The same proposal may then produce different executed commands.

For frozen Near, Gentle and Both choices, adding the two recoil polarities to the original two-arm tests reduced firsts / pairs to 17/8, 15/7 and 10/2. Including delayed start separately gave 7/4, 11/7 and 5/1. Requiring both tests separately gave 7/4, 11/7 and 4/1. The timing stress exposed more losses than recoil alone.

## Joint challenge and informed timing

[Optimize](../../scripts/continual/shared_departure_joint.py) on both start timings crossed with both lag shapes and all three recoil levels. One proposed rate sequence per release faces the whole grid. Keep a nominal score at least as good as the original carry tape. Initialize from all five earlier motions. In this supplement a stronger result can reflect additional search budget and exposure to the stress family. The selected initial candidate uses the same nominal retention filter and ranking at the spin anchors.

Each cell gives first scores / pairs on the full spin grid and **all twelve combinations simultaneously**. The Gentle supplement covers only the ten activated .78 offers as [specified separately](GENTLE.md).

| Cases | Carry | Frozen first search | Best eligible initial | Joint search | Joint with margin |
|---|---:|---:|---:|---:|---:|
| Gentle .78 / 10 | 8 / 3 | 8 / 6 | 10 / 7 | 10 / 7 | 8 / 7 |
| Near / 22 | 17 / 0 | 6 / 3 | 17 / 3 | 20 / 7 | 7 / 4 |
| Both / 22 | 8 / 0 | 4 / 1 | 9 / 1 | 12 / 2 | 3 / 1 |

No ordinary carry score was displaced under these worst-case comparisons. That does not imply headroom was preserved. For example, Near reduced first scores with margin from 16 to seven. Joint Near scored on all four first offers, with one pair. Joint Both scored on two of those four without a pair. Every joint pair was on .78. At the actual recorded spin, body and timing, joint Near and Both had 32 and 26 total hits respectively vs 22 carry. Neither made 165211 score at its original spin.

### Which .78 releases worked without knowing spin direction?

Across all 132 conditions per Gentle case, require both contacts on the same proposed rates. The tested signed spin tolerance below is the largest centered integer radius in rad/s with **every** intermediate integer spin passing under all 12 variants. Values are retrospective with no new selection. In the other columns take the minimum across both hits, variants and the original −5 through +5 spin grid. Extra timing is measured at impact before the recorded stop.

| Release | Spin ± ordinary / with margin | Lift mm/s | Rise mm | Inside edge mm | Time left ms |
|---|---:|---:|---:|---:|---:|
| 165203 | 10 / 9 | 133.8 | 79.9 | 25.9 | 131.7 |
| 165204 | 10 / 9 | 148.5 | 83.8 | 30.0 | 163.3 |
| 165210, first | 7 / 6 | 102.8 | 70.5 | 10.3 | 176.7 |
| 165219, first | 8 / 7 | 123.2 | 95.2 | 14.9 | 456.7 |
| 165220 | 12 / 11 | 117.2 | 89.7 | 35.0 | 130.0 |
| 165223 | 10 / 9 | 135.5 | 95.2 | 16.8 | 110.0 |
| 165224 | 11 / 10 | 88.8 | 63.9 | 29.5 | 158.3 |

At 165204 the limiting lift was 148.5 mm/s on the first powered hit. The other three releases, 165211, 165230 and 165231, supported only one powered hit throughout the grid. The seven pair witnesses span the first three setups. The fourth has none. Among all ten, reapplying the limits changed at least one delayed rate on six releases. At the actual higher spins only 165219 and 165224 earned a pair, with 11 total hits vs 10 on carry. The gentle assumption is consequential.

For the delayed schedule, keep the first contact fixed, then switch to the original target at read eight (267 ms after release) and resume the nominal rates subject to projection. This phase correction gave only six firsts and five pairs when required to succeed alongside the unchanged on-time schedule. Granting the search knowledge of that delay and a free continuation from read eight restored ten firsts and seven pairs. No extra pair appeared. It remains blind to the spin sign. The original shared sequence already achieved that count without a timing-specific continuation.

Joint Near's seven pair witnesses covered centered integer offsets around the recorded spin of ±3 through ±6 rad/s. On Both only 165203 and 165204 had pairs, reaching ±13 and ±15 around zero respectively. This gives feasibility scales for these movements. It does not give a necessary estimation accuracy for an active player.

## Motion cost and relevance to the arm

The [frozen span check](SPAN.md) uses [code](../../scripts/continual/shared_departure_span.py) with the [CL1590](../cl1590_matched_opening/README.md) pitch tangent. On the seven Gentle successes, median original measured movement was −5.48 mm at 100 ms and −15.72 mm at 200 ms after permission. The joint plans gave −4.36 and −6.37 mm, delayed −1.27 and −6.73 mm. Recorded Desk 65 activations had medians of **+6.3 and +21.8 mm**. The alternate plans still move in the opposite direction. These are encoder projections on different histories. They do not measure true blade travel or validate the simulation.

On the ten .78 releases with nominal onset, Gentle's joint search raised rapid measured turns from 6 to 10 and issued turns from 10 to 28. Median modeled speed fell from 18.14 to 15.14°/s, jerk divided by speed rose from 552 to 572 s⁻². Maximum displacement from the first stopped read over the next 500 ms increased from 1.31° to 2.38°. A rapid turn is a second reversal within three reads on a joint using rates over 3°/s, including the response to the last active write. For Near across all 22, rapid measured turns fell from 17 to 12, while maximum stopped displacement rose from 1.31° to 1.68°. Both had 19 turns and 1.86°.

**Practical implication.** Continuous timing without a jump back to the old phase is worth testing for gentle, energetic drops. The unknown spin range matters even at the first score. Prioritize checking realistic spin ranges, activation timing, and whether a movement consistent with observed arm direction retains this margin. The low-restitution and higher-spin conditions need separate evidence before a shared opening is justified. No motion here was sent to a controller.

## Reproduce and inspect

The main search used 12 rounds of 96 candidates per spin set and nine rounds per continuation cut. The joint search used eight rounds with rotating recoil screens, rechecking finalists under all 36 anchor worlds, then six extra rounds for the informed delayed continuation. Reissue the selected solutions on the unmodified CL1294 evaluator. The main audit also checks all three spin anchor families against the instrumented evaluator, including the earlier nominal score. Every tape retains the original stop and other axes.

The compressed search contains absolute pitch counts from activation through the final active write. Audit scores are strings per world and movement, indexed by the stored spin grid. Each digit is three times the ordinary streak capped at two plus the stricter streak capped at two. The joint archive orders full-grid controls as carry, frozen, eligible initial and joint. Its timing comparison orders phase correction then informed continuation. Span rows order ordinary then strict, each with first and pair radii. A radius of −1 means failure at center. Read the first-step motion comparison as carry, selected, delayed.

Use a disposable checkout with generated compressed outputs removed and the protocols kept. Embedded timings vary. CPU seconds were 93.1 for search, 15.2 audit, 157.8 joint, 11.3 span and 2.34 for eight passing tests. An initial 5.35 s run stopped on a prefix equality assertion. Rebuilding the projection from the chosen opening fixed that check before the reported search. Total about 286 CPU seconds on one core including checks. No additional training, private tests or hardware.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
sha256sum --check artifacts/cl1666_shared_departure/files.sha256
.venv/bin/python -m scripts.continual.shared_departure
.venv/bin/python -m scripts.continual.shared_departure_audit
.venv/bin/python -m scripts.continual.shared_departure_joint
.venv/bin/python -m scripts.continual.shared_departure_span
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_shared_departure.py
```
