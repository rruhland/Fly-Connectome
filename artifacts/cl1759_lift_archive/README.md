# CL1759 · Learning several ways to lift

**Reject the original selector.** Choosing a learned feedback law by similarity of Ready movements cost six powers on 88 historical offers. A stronger drive in the archive recovered openings on fast arms. The rule identified after seeing those outcomes gained one opening but lost two repeats on 48 disjoint offers. On the same 48 launches with two new actuator draws each, it gained three openings without displacing any. The total advantage of two powers vanished under timing shifts.

[Protocol](PROTOCOL.md) · [Practice](../../scripts/continual/lift_archive.py) · [Fit](fit.json.gz) · [Screen](../../scripts/continual/lift_archive_screen.py) · [Results](results.json.gz) · [Tests](../../tests/test_lift_archive.py) · [Hashes](files.sha256)

## What was learned

Use [CL1755](../cl1755_strike_lookup/README.md)'s first 72 films for practice. Each of the 70 active movements has an original and a perturbed arm, using the same Ready references and reconstructed encoder readings on the latter. Each policy learns four gains per pitch axis applied to the positive and negative parts of the optical drive after a tanh transform, the previous issued rate and the gap from target to encoder. Keep the existing motor, bounded writes, brake and expiry. No policy can see arm parameters, contact truth or future optical data.

Follow the [QDax MAP-Elites update](https://github.com/adaptive-intelligent-robotics/QDax/blob/46b8feecae26d79414ce7a1ce731e5cfbeb9837d/qdax/core/map_elites.py#L152-L198) and [competition within a cell](https://github.com/adaptive-intelligent-robotics/QDax/blob/46b8feecae26d79414ce7a1ce731e5cfbeb9837d/qdax/core/containers/mapelites_repertoire.py#L202-L248). Sample policies from the retained archive and the highest-scoring policy, perturb gains in opposite directions, grade on paired outcomes and keep one winner per movement cell. The descriptor is mean signed change in pitch reference after four and eight writes across all practice examples, grouped every two counts. Losses carry double weight. Ten rounds of 64 additions retained 18 cells. The winner earned 182 powers against 180 original over 140 practice reissues. The simulator supplies practice grades only. No backpropagation.

The test motor starts every attempt with [CL1750](../cl1750_table_observer/README.md)'s table-conditioned response estimate from 60 ordinary Ready receipts. The local rule weights practice advantages by distance to the current eight-read step response. Global uses the highest mean advantage from the same archive. Reflected reverses the Ready key about the practice mean. All have the unchanged motor as an option. Active updates learn from the motor's own quantized encoder increments. Frozen controls retain the same Ready evidence and disable those updates. The archive stays fixed throughout the test.

## Primary decision

Reissue commands on the later 88 films from CL1726, CL1737, CL1749 and CL1750. Count consecutive pre-expiry powered lifts from physical impact two with upward speed over 50 mm/s and rise at least 45 / 50 mm. The floor sums each offer's minimum count across 13 shifts in ±10 ms. Reach counts at 45 mm include the two inactive offers. All medians were one. No four or eight.

| Motor | Powers | Floor | Reach 1 / 2 / 3 | Lost openings / repeats | Rapid turns issued / measured |
|---|---:|---:|---:|---:|---:|
| Unmodified | 107 / 99 | 91 / 90 | 74 / 28 / 5 | 0 / 0 | 93 / 81 |
| Global | 103 / 96 | 89 / 87 | 72 / 27 / 4 | 2 / 4 | 95 / 79 |
| Local | 101 / 94 | 89 / 86 | 72 / 25 / 4 | 2 / 6 | 100 / 83 |
| Reflected | 108 / 101 | 91 / 89 | 74 / 29 / 5 | 0 / 1 | 96 / 78 |
| Unmodified frozen | 106 / 98 | 85 / 84 | 74 / 28 / 4 | 1 / 3 | 87 / 85 |
| Global frozen | 101 / 94 | 83 / 79 | 73 / 26 / 2 | 2 / 7 | 99 / 80 |
| Local frozen | 100 / 93 | 83 / 78 | 73 / 25 / 2 | 2 / 8 | 98 / 86 |

On the 28 first attempts all three active alternatives earned 32 powers against 31. The single gain was a third lift on 175082. On 60 later offers the local motor earned 69 vs 76, losing the opening on 172624 and 174920. Removing the strongest installation left a deficit of seven overall. Local measured speed averaged 18.63 vs 18.70°/s and jerk per speed 486 vs 481 s⁻². Peak travel over 500 ms after expiry fell from 3.887 to 3.827°. All five axes contribute. Extend held commands where needed. Two active tapes ended without observed expiry and are excluded from the 84 stop comparisons.

## What could a better choice recover?

The best individual policy in hindsight for each offer could reach 131 / 125 nominal powers or 119 / 116 floor powers while matching or beating every unmodified grade across both heights and all times. These are separate upper bounds. No selection rule receives these grades.

[Exploratory stress](../../scripts/continual/lift_archive_sensitivity.py) · [All grades](sensitivity.json.gz)

Require one choice per offer to improve both nominal and floor scores at both heights, preserve every paired grade and add no rapid turns in either stream. Ten offers qualified across the timing shifts. Eight qualified after also shifting release y by ±8 mm. Seven qualified when additionally testing x spin at ±8 rad/s instead of shifting position. Six survived the full 117 combinations of time, position and spin. Three remained when requiring no extra post-expiry travel. These comparisons hold the images and movement fixed.

## Exploratory split and disjoint check

All six remaining opportunities had a mean three-read Ready response above .45, the existing motor's response center. Each had a successful choice in one of the two most positive excursion cells. Among those two, policy 15 had the stronger nominal performance on this faster subset. It had **negative mean practice advantage even on faster arms**. Selecting it used test outcomes.

The [locked follow-up rule](../../scripts/continual/lift_archive_rule.py) uses policy 15 only above .45 and keeps that decision for the whole offer. On the 88 discovery offers this gave 115 / 111 powers and 104 / 101 floors. Seven new openings and seven lost repeats. The 28 first attempts rose from 31 to 36. Always using policy 15 cost 11 powers on the slower active subset. These results motivate the independent check.

[Film recovery](../../scripts/continual/lift_archive_films.py) · [Disjoint films](extra_films.json.gz) · [Check](../../scripts/continual/lift_archive_extra.py) · [Results](extra.json.gz)

Reconstruct all prior commands and contacts on the 48 CL1705 and CL1709 offers. These historical players earned 40 and 27 powers. The common table-conditioned comparison resets the response on each preparation and earned 39 and 26. Also draw a fast and a slow actuator independently per launch and reconstruct Ready measurements. The rule selected policy 15 on 16 original, 48 fast and three slow reissues.

| Arms and rule | Powers | Floor | Reach 1 / 2 / 3 / 4 | Rapid turns issued / measured | Median / peak after expiry, ° |
|---|---:|---:|---:|---:|---:|
| Original 48, unmodified | 65 / 64 | 62 / 58 | 44 / 17 / 4 / 0 | 35 / 33 | .210 / 3.038 |
| Original, split | 64 / 63 | 61 / 57 | 45 / 15 / 4 / 0 | 33 / 30 | .263 / 3.038 |
| Original, reversed | 60 / 59 | 56 / 55 | 41 / 16 / 2 / 0 | 39 / 31 | .537 / 3.275 |
| Original, always | 59 / 58 | 55 / 54 | 42 / 14 / 2 / 0 | 37 / 28 | .548 / 3.275 |
| Reassigned 96, unmodified | 124 / 121 | 116 / 113 | 83 / 35 / 6 / 0 | 74 / 62 | .285 / 4.081 |
| Reassigned, split | 126 / 122 | 116 / 113 | 86 / 33 / 6 / 1 | 74 / 58 | .409 / 4.081 |
| Reassigned, reversed | 116 / 113 | 108 / 102 | 81 / 29 / 6 / 0 | 69 / 64 | .661 / 4.330 |
| Reassigned, always | 118 / 114 | 108 / 102 | 84 / 27 / 6 / 0 | 69 / 60 | .803 / 4.330 |

No displaced 45 mm opening by the active split on either panel. Six powers gained and four lost on reassignment. Omitting the strongest installation erased that advantage. The eight original first attempts tied at 11 powers and the corresponding 16 reassigned reissues tied at 22. No eight. With active updates frozen the split earned 62 / 61 vs 63 / 62 on original arms and 122 / 119 vs 125 / 122 reassigned. On reassignment the active split raised measured speed 19.14 → 19.83°/s and lowered jerk per speed 466 → 439 s⁻². Stop comparisons cover 46 and 92 observed expiries respectively. The check fails both the original-arm and timing requirements.

## Where the trade-off arose

[Contacts](contacts.json.gz) · [Diagnostic plane](../../scripts/continual/lift_archive_contacts.py) · [Exchange](../../scripts/continual/lift_archive_exchange.py) · [Exchange results](exchange.json.gz)

Every nominal opening rescue by the split corrected insufficient upward speed. On 170912 the first powered crossing rose from 47.6 to 137.6 mm/s. Every loss began at the next powered crossing. On 170904 it moved from 58.3 to 76.8 mm off center, just outside the 76 mm disk, despite enough upward speed. The diagnostic extends the contact plane only for measuring such misses. It does not award a hit.

Every changed nominal score first diverged in command before the first optical revision. Exchanging just the feedback gains at revision while leaving all encoder updates active shows why that timing alone is inconclusive. Applying the learned gains only from revision onward still reproduced all seven opening rescues and all six episodes with lost repeats on discovery. On the disjoint original arms the later gains alone reproduced the opening and both lost repeats. On reassigned fast arms they reproduced two of three rescues and three of four losses. The early gains alone failed to recover any of those three. Test how responses to the revised flight alter the next crossing.

## Limits and reproduction

This is a development study with previous bounce practice and fixed images, pan, roll and release permissions. Each active learner receives its own arm feedback. New camera observations after movement changes, retention on table play and real performance remain untested. The reassigned reissues share all 48 launches. No hardware actions, new approvals, deployment or qualification.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) with one numerical thread. Run each generator in a separate clean copy with only its own output absent. Keep the supplied predecessors and pinned fit, since runtime accounting changes file hashes. The seven commands used 163.99 measured process and child CPU seconds including serialization. Their internal counters sum to 161.37 seconds before final writes. Tests are independent of simulation imports.

```sh
.venv/bin/python -m scripts.continual.lift_archive
.venv/bin/python -m scripts.continual.lift_archive_screen
.venv/bin/python -m scripts.continual.lift_archive_sensitivity
.venv/bin/python -m scripts.continual.lift_archive_films
.venv/bin/python -m scripts.continual.lift_archive_extra
.venv/bin/python -m scripts.continual.lift_archive_contacts
.venv/bin/python -m scripts.continual.lift_archive_exchange
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_lift_archive.py
sha256sum --check artifacts/cl1759_lift_archive/files.sha256
```
