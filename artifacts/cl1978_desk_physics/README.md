# CL1978 · More leverage, extra fall or more retained energy?

**Keep the current Ready pose.** A moderately extended arm produced no powered pairs under the weak constant response. Additional fall gave the same Desk motor eleven pairs. Increasing the simulated contact coefficient by .12 at the original height gave twelve. The latter is a sensitivity test. There is no measurement that changing a ball or paddle on the real arm would produce it.

[Plan](PROTOCOL.md) · [Practice](PRACTICE.md) · [Challenge](COMPARE.md) · [Lock](lock.sha256) · [Summary](summary.json)

## Separate pose and release

Use the [CL1538 CAD grid](../cl1538_arrival_posture/README.md) to maximize pitch leverage with the same pan, at most 70 mm center displacement and 25 mm vertical shift. The simulated level reference shifted 65 mm forward and 21 mm lower. Total center lever grew from 828 to 922 mm. Static shoulder load rose from .532 to .829 Nm. Keep the side camera in the same world location, the wrist on the tool and the ball centered relative to the changed reference, with the same random offsets. In the load stress the angular response shrinks and slows in proportion to lost CAD torque headroom. This is a hypothetical new starting pose and response, outside the old movement envelope.

**All 64 offers per row.** Eight held combinations of body response, grip, flex and camera geometry and timing. Strict [CL1958](../cl1958_field_session/README.md) activation, public observations, separate receipts and moving-camera proxy. Every row uses the same releases and the unchanged CL1956 Desk motor. Count consecutive active returns from collision two, local upward surface speed above 50 mm/s and actual rise from separation through the earlier of expiry or 60 reads at 30 Hz. Columns show releases reaching one through four returns. No powered initial hits or runs of eight in this table. No stationary control powers or cues on eight simple two-second stationary waits.

| Constant coefficient | Activated / late | Median lead | 45 mm | 50 mm |
|---|---:|---:|---:|---:|
| Original .55–.64 | 38 / 1 | 33 ms | 27 / 0 / 0 / 0 | 22 / 0 / 0 / 0 |
| Extended | 37 / 1 | 32 ms | 29 / 0 / 0 / 0 | 26 / 0 / 0 / 0 |
| Extended with load | 37 / 1 | 32 ms | 27 / 0 / 0 / 0 | 21 / 0 / 0 / 0 |
| Extra 40 mm of fall | 55 / 0 | 45 ms | 52 / 11 / 0 / 0 | 44 / 10 / 0 / 0 |
| Original height, .67–.76 | 38 / 1 | 33 ms | 36 / 12 / 2 / 0 | 36 / 11 / 2 / 0 |

**Height breakdown, post hoc.** The 18 new activations supplied 17 openings and six pairs. One previous activation was lost. On the 37 common activations median lead rose from 33 to 53 ms, openings from 27 to 35 and pairs from zero to five. Fall speed and available travel time changed together. All eleven pairs came in just two rooms, eight and three. At 45 mm there were 25 opening gains and no losses. At 50 mm there were 23 gains and one loss. On twelve offers matching measured speed within 10%, measured jerk per speed rose from 415 to 451 s⁻² and rapid turns from 1.63 to 2.42/s. With the independent broad motor, extra fall gave ten pairs but only three at 50 mm. Do not prescribe a higher release. This challenge omitted hands and the observed real tip drift.

**Camera mismatch.** Apply [CL795](../cl795_desk_landmarks/README.md) to the two near-face image lows. Across eight [public Desk 65 activations](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65), median interval 224 ms and signed lateral displacement +2.41 held ball radii, all positive. In these simulated original Desk runs, 38 readable pairs had median 235 ms and +.15 radii, 22 positive. Higher release gave 261 ms and +.21 radii. Neither image marker measures contact or complete 3D drift. All 38 original activations made a positive pitch increment on at least one axis before decreasing that axis. [CL1975](../cl1975_field_budget/README.md) found this absent in the real opening records. Neither the activated fraction nor the rates demonstrate hardware behavior.

## How the movement learned

The [pilot](pilot.json.gz) kept delayed side optics fixed relative to the blade and varied one factor on each of 192 draws. With broad, six powered pairs became seven under loaded reach, 17 after 40 mm extra fall and 114 with .12 more restitution. Level and centered together gave eight. Making the blade rigid gave three. Advancing the arm response by 20% of a read gave seven. Of the 74 stronger-response offers ending at exactly two, 40 lacked another physical contact. This motivated testing lateral image feedback.

Fit the [direct motor](../../scripts/continual/desk_physics_motor.py) by [population search](../../scripts/continual/desk_physics_train.py) from CL1956 broad, once per response distribution and matched blind control. Use the same 96,000 practice trials per fit. Both read issued positions and rates, encoders and changes, and delayed optical gap and speed. The additional feedback reads signed offset and filtered drift with height and vertical speed interactions. Pan and roll hold. Pitch limits are 34 counts from reference, eight per 33 ms and four of change while active. The loss charges effort, jerk and rapid turns. No impact state, hand-coded stroke, setup selection, planning, teacher, training label or backpropagation during control. Parameters stay fixed. There is no table-only donor or online learning test.

On the [development screen](screen.json.gz) of 192 other offers the stronger-response fit made 48 triples on higher rebound vs 39 independently trained blind, 44 masking the input and 45 reversing it. On weaker contact the same fit gave 102 openings and six pairs vs 120 and seven with Desk. [Mixed practice](mixed.json.gz) reached 118 and seven on weaker, 190 and 124 on stronger. The full challenge below uses fresh setups and detectors.

## Which variable limits longer runs?

The [responsive challenge](../../scripts/continual/desk_physics_challenge.py) fixes the same 64 releases and eight rooms. For each of four [CL1549](../cl1549_impact_law/README.md) laws, set each response level once per room at 2 m/s normal impact and zero offset. Keep every active and missed attempt. With **one unchanged broad motor** the entries are 45 mm runs reaching one through four. The 50 mm columns count pairs only.

| Law | Base | +.12 | 50 mm pairs, base → +.12 |
|---|---:|---:|---:|
| [Constant](proxy_constant.json.gz) | 21 / 0 / 0 / 0 | 37 / 18 / 3 / 2 | 0 → 17 |
| [Speed dependent](proxy_speed.json.gz) | 33 / 8 / 0 / 0 | 37 / 23 / 5 / 2 | 3 → 23 |
| [Disk recoil](proxy_disk.json.gz) | 19 / 0 / 0 / 0 | 37 / 16 / 2 / 0 | 0 → 14 |
| [Both](proxy_both.json.gz) | 28 / 1 / 0 / 0 | 37 / 20 / 3 / 2 | 0 → 19 |

These 256 interventions per level are correlated. Stronger response gained 70 pairs and displaced two. Removing the best entire room left a net gain of 49. Median active powers per offered release rose from zero to one. Yet on just 25 nonzero measurements within 10% speed, measured jerk per speed rose from 515 to 548 s⁻² and turns from 5.80 to 9.04/s. Across all 256, mean joint travel in the 500 ms hold rose from 4.54 to 11.84 counts. Terminal references remain far from Ready. This is evidence that retaining more energy can help repeated bounces under the model. [CL1522](../cl1522_desk_energy/README.md) found that the public records leave the real response to later impacts unresolved.

**No lateral motor promotion.** Aggregate both levels in all four laws over 512 interventions. Weak and stronger levels use the same motor throughout each row. Here the movement columns report measured jerk per speed and rapid turns per second, averaged over the whole two-second window including inactive time. The full report also includes command, joint-level, active-only and stopping costs.

| Practice and feedback | 45 mm, one through four | Pairs at 50 mm | Jerk / speed | Turns/s |
|---|---:|---:|---:|---:|
| CL1956 Desk | 265 / 48 / 4 / 0 | 42 | 275 | 1.58 |
| CL1956 broad | 249 / 86 / 13 / 6 | 76 | 334 | 4.81 |
| Weak, lateral | 273 / 72 / 10 / 1 | 63 | 262 | 1.85 |
| Higher, lateral | 254 / 107 / 31 / 16 | 95 | 359 | 4.40 |
| Mixed, blind practice | 265 / 106 / 21 / 7 | 96 | 295 | 3.51 |
| Mixed, mask at evaluation | 259 / 108 / 29 / 7 | 93 | 283 | 2.39 |
| Mixed, reversed sign | 261 / 101 / 22 / 11 | 85 | 280 | 2.53 |
| Mixed, lateral | 260 / 103 / 23 / 5 | 87 | 281 | 2.51 |

Mixed lateral gained eight pairs, lost eleven, gained two openings and lost seven vs mixed blind. At 50 mm it gained six pairs and lost fifteen. At similar speed, issued jerk per speed rose from 652 to 670 across 210 interventions while measured fell from 485 to 463 across 235. Mixed lateral powered zero triples on weak responses and 23 on stronger. The higher-rebound specialist got 29 triples across the 256 stronger interventions, 16 reaching four, peak six. It lost 20 openings in aggregate on weaker material vs Desk. No run of eight.

## First offer in each room

[Rendered MJPG](mjpg_both.json.gz) uses the same first offer per room under combined speed dependence and recoil. Five of eight activated. At weaker response Desk and broad made four and three openings, zero pairs. Mixed lateral and higher-rebound lateral each made four openings and two pairs. Both lost both pairs at 50 mm. At stronger response both earlier motors made three pairs. Mixed lateral and higher-rebound lateral each made five pairs, including one run of three and six respectively, retained at 50 mm. This tiny subset shares the same physics and excludes hands. There is no real motion or release authorization.

**Reproduce** with [the script](reproduce.sh) in a separate checkout at the pinned sources, generated outputs absent. NumPy 2.5.4 and OpenCV 4.12.0, one numerical thread. The [tests](../../tests/test_desk_physics.py) include deterministic closed-loop reissue. Together with field rates and session, 29 passed. CPU 665.91 s summed over the six fits, pilot, development screens, locked comparisons and [report](../../scripts/continual/desk_physics_report.py). Excludes inspections, repeated development checks, compiler children and tests. Timing fields and NPZ metadata can change on reproduction. [Checksums](files.sha256)
