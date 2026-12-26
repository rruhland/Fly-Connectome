# CL1439 · The second and fourth misses have different causes

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/spin_prefix.py) · [Branches](../../scripts/continual/spin_ambiguity.py) · [Results](results.json) · [Follow-up](FOLLOWUP.md) · [Impulse accounting](../../scripts/continual/spin_impulse.py) · [Impulse data](impulses.json) · [Tests](../../tests/test_spin_ambiguity.py)

**Changing only the initial x spin to zero rescued 11 of 12 powered seconds on CL1434. It rescued none of the five lost fourths.** Four of those five reversed their sideways velocity after the first strike. All four came from the same installation. The first optical revision still allowed four of five fourth contacts in hindsight, including two powered. The next revision allowed none.

## Why the ball left the paddle

Replay all 32 online offers each from [CL1434](../cl1434_lively_surface/README.md) and [CL1420](../cl1420_as_placed/README.md) under their own recorded motion. The independent sliding solver agreed on 548 contacts across 64 original starts and 128 small perturbations. Maximum absolute discrepancy was below 2.3 × 10⁻¹³. The usual powered run starts at encounter two and requires >50 mm/s upward paddle speed and ≥45 mm rise on every strike. The usable radius is 76 mm.

All 24 CL1434 edge endings were farther along the handle than across it, as were all 13 CL1420 edges. For CL1434 the twelve missed seconds lay 76–126 mm along the handle and at most 33 mm across. The five missed fourths were 88–199 mm along it and at most 11 mm across. Every second or third miss went opposite the sign of the released ball's x spin.

| CL1434 missed encounter | Cases | Median radius | Zero x spin, contact / powered with earlier wins | Reversed x spin, same criterion |
|---|---:|---:|---:|---:|
| Second | 12 | 95.8 mm | 12 / 11 | 10 / 10 |
| Third | 7 | 133.2 mm | 7 / 5 | 0 / 0 |
| Fourth | 5 | 110.9 mm | 0 / 0 | 0 / 0 |

Only one of those five pairs survived zero x spin. A change to spin before the first strike affects the entire flight sequence. For an explanation at the original trajectories, the follow-up resolved every change in world-y velocity into normal and tangential impulse per unit mass. The integrated contributions use the time remaining until the missed crossing. They sum with the release velocity contribution to the measured world-y travel since contact one. Starting offset, paddle movement and the projection onto the local handle remain in the separate geometry term. Medians across offers need not sum.

- **Second misses.** Median travel on the first flight was 100 mm in magnitude. The tangential impulse contributed a median 71 mm toward the miss and the normal impulse 42 mm. CL1420's six missed seconds showed the same dominant tangential term. Zeroing x spin restored all six contacts and powered five.
- **Fourth misses.** All five left at negative y. In room 3 on 142028, 142030, 142034 and 142035 the initial positive sideways velocity became negative by the second strike. The normal impulses at each of the three strikes pushed toward the edge, while tangential impulses opposed them. On 142016 in room 1, sideways velocity was negative throughout and initial tangential impulse dominated. The lone CL1420 fourth miss also reversed.
- **Remaining margin.** Before the third strike, median lateral velocity was −.133 m/s on the five misses vs −.036 on the eight pairs that got another contact. The third strike added a negative normal contribution on 5/5 vs 7/8, with median magnitudes .336 vs .272 m/s. Median lateral velocity afterward was −.346 vs −.205 m/s. A negative impulse alone would give many false alarms.

## How early could these losses be corrected?

Compare 125 combinations of pitch offsets across shoulder, elbow and wrist, including the unchanged sequence. Keep original later camera decisions and expiry. Each offset ramps toward −16, −8, 0, 8 or 16 counts at four counts per exchange. Every command respects both 34-count position limits and the eight-count step limit. Compare the five common offsets. Select by outcome per offer. Counts include only recoveries preserving the earlier powered run.

| CL1434 loss | Public start of edit | Available | Recovered contact / powered | Common offsets only |
|---|---|---:|---:|---:|
| Second | Activation | 12 | 1 / 1 | 1 / 1 |
| Second | First revision | 11 | 1 / 1 | 1 / 1 |
| Third | Activation | 7 | 1 / 1 | 1 / 1 |
| Third | First revision | 7 | 1 / 1 | 1 / 1 |
| Third | Second revision | 7 | 0 / 0 | 0 / 0 |
| Fourth | Activation | 5 | 4 / 2 | 4 / 2 |
| Fourth | First revision | 5 | 4 / 2 | 4 / 1 |
| Fourth | Second revision | 5 | 0 / 0 | 0 / 0 |

Only two of twelve second misses had at least two 30 Hz exchanges from activation to strike one. First revisions arrived 3.2–5.85 exchanges before the second miss but after the steering impulse. In contrast, first revisions on fourth misses led strike three by 11.55–15.5 exchanges. Second revisions still led it by 2.55–5.5 exchanges yet could not recover contact. The best median radius achievable with earlier wins intact went from 45.3 to 103.5 mm. On CL1420 the independent activation menu recovered three of six lost seconds with power. Editing at the first revision recovered the lone missed fourth without power.

## What invisible spin costs

Opposite x spins give identical approaches with the unmarked ball. We checked identical first contact speed, time, height, radius and both tangent coordinates for each paired edit. The same edit on both signs powered the second on 8/32 CL1434 offers vs 5/32 with unchanged commands, and 9/32 vs 5/32 on CL1420. Allowing a different edit per sign added **zero** offers meeting this two-sign criterion. The median best worst-sign second radius was 89.2 mm on CL1434, above the 76 mm edge, vs 71.9 on CL1420. No shared edit powered a pair on both signs in either history. Separate edits could do so on only one CL1420 offer.

Selecting an activation edit for the opposite spin by longest run, then smallest offset norm, cost two CL1434 hits on 142001 and 142020, including one opening drop, and one CL1420 hit on 142033. No gains. These hindsight choices cannot be made using pre-contact images. The more important obstacle within this menu was insufficient authority on at least one spin sign.

**Scope.** This is an offline diagnostic. Subsequent commands remain those observed under the original spin, so opposite-sign outcomes can be disadvantaged by feedback intended for the actual flight. The menu measures opportunity under fixed later decisions. It cannot bound a controller that responds differently to changed observations. The histories reuse releases, differ in prior experience and have few fourth opportunities. No estimate of physical spin, learned correction, new motion permission or online gain follows. A future test could ask whether public observations by the first revision can predict excess cumulative tilt through strikes two and three while protecting opposite-direction misses.

Run from the repository root using the saved [CL1434](cl1434.json) and [CL1420](cl1420.json) prefixes. To reconstruct prefixes independently, run `python -m scripts.continual.spin_prefix` in a scratch copy. Timing fields change output hashes. Run `python -m scripts.continual.spin_ambiguity`, then `python -m scripts.continual.spin_impulse`, then `python -m pytest -q tests/test_spin_ambiguity.py`. CPU 70.95 s for extraction across both histories, 10.53 s for paired branches, 2.63 s for impulse attribution. Six tests passed.
