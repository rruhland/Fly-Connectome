# CL1828 · Does delaying wrist reversal buy a second powered hit?

[Primary protocol](PROTOCOL.md) · [Historical film results](results.json) ·
[Exact travel check](distance.json) · [Follow-up plan](FOLLOWUP.md) ·
[Transfer screen](transfer.json.gz) · [Fresh camera roster](RESPONSIVE.md)

Development simulation. [CL1820](../cl1820_context_reuse/README.md) found
two movements reaching the same lower wrist limit with different subsequent
lift. We can change the timing while preserving both ends of travel. Delaying
the whole action improves speed at the second encounter. The ball still rises
too little to count. Delaying recovery alone has much less effect.

## What the wrist change caused

The [film intervention](../../scripts/continual/wrist_reversal_screen.py)
uses all 36 weak CL1820 replacement-player films. On 34 the player activated,
the wrist hit its lower command limit and later reversed. All 34 retained
identical wrist minima and maxima after each intervention. The other four
joints' issued commands were identical throughout. The two inactive trials
stay in the full score and have no eligible wrist change.

We delayed either the whole wrist action or just its release from the limit
by two or four writes, using the original limiters. These changes copy
recorded increments for diagnosis only. Other feedback sees fixed camera
images. The two eligible encounters follow the initial passive collision.
Each power requires upward surface speed above 50 mm/s and rise at least
45 mm before expiry, counted consecutively. Speeds and rises below are
means on the 34 matched motions, including failed openings.

| Change | First speed mm/s | First rise mm | Second speed mm/s | Second rise mm | Openings | Pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unchanged | 262.5 | 71.4 | 45.8 | 15.5 | 34 | 0 |
| Whole wrist +2 | 207.8 | 63.5 | 123.7 | 19.0 | 33 | 0 |
| Release +2 | 262.5 | 71.4 | 54.2 | 16.1 | 34 | 0 |
| Whole wrist +4 | 140.8 | 51.4 | 178.4 | 22.3 | 24 | 0 |
| Release +4 | 262.5 | 71.4 | 54.6 | 16.1 | 34 | 0 |

The whole two-write delay moved the mean first occurrence of minimum
command from 9.68 to 11.68 writes after the pre-action sample. Mean
absolute command path was 85.82 counts unchanged and 85.79 under either
two-write change. Measured wrist ranges were 3.378°, 3.355° and 3.382°
respectively. Command matching allows small mechanical differences.

A [stricter post hoc check](../../scripts/continual/wrist_reversal_distance.py)
matches cumulative absolute command path too. Of 33 exact matches, delaying
the whole action two writes increased second speed in all 33 and second rise
in 32. Speed cleared threshold in 25 vs 15 originally. Maximum second rise
was 30.28 mm. Four writes cleared speed on 32 with peak rise 35.51 mm.
The change to the first collision also brings the second encounter earlier.
The whole-action contrast therefore includes effects through the first lift.

## Two attempts to learn the timing

The [first player](../../scripts/continual/wrist_reversal.py) shifts each
joint's CL1820 feedback smoothly based on the public opening, pose and Ready
response. Each clock stays monotone. A [40-round search](fit.json) on 79
older weak practice films improved the composite reward while nominal
powers fell 77 → 76. On the 36 evaluation films all clock variants scored
34 singles and zero pairs. For the 35 common observed encounters, including
one inactive case, full timing increased mean second speed 44.5 → 125.9 mm/s
and rise 15.4 → 20.9 mm. The CL1813 landing feedback scored 39 powers
including five pairs with either its own or the fixed images. The first
player failed its advancement rule.

The [second search](../../scripts/continual/wrist_reversal_room.py) began
from that stronger landing feedback. The correction moves a fraction of
the remaining permissible rate change in either direction. The controller
uses the opening descent, elapsed reads, live body estimate, displacement
and prior command change. Its time basis references the same .61
coefficient for every drop, including .64 and .67. It retains the landing feedback's optical
revision, braking, stops and gates. Both searches use opposing random
perturbations with simulated reward. Material and contact information
enter training and evaluation only. Each offer starts anew. This tests
reuse of learned weights across setups, with no inference of which setup
should receive the specialist.

After adding 24 CL1813 weak practice films, the follow-up gained 105 → 108
powers across 103 training films, all three gains in the older subset.
The 12 varied CL1820 weak releases were excluded from fitting, though seen
in the prior study. The screen used landing images. Unchanged, wrist alone,
other joints alone and full all scored 12 powers including one pair.
The sum of per-release minima over 13 timing offsets spanning ±10 ms was
11, 12, 11 and 12 respectively. Full timing's mean second rise fell
25.45 → 25.32 mm. The only floor improvement was seed 182007, where
the second power survived all 13 offsets with wrist alone and full timing
vs 11 offsets originally. This met the exploratory responsive-test rule.

## Responsive comparison

[Controller](../../scripts/continual/wrist_reversal_play.cjs) ·
[Generation](../../scripts/continual/wrist_reversal_play.py) ·
[Independent check](../../scripts/continual/wrist_reversal_play_score.py) ·
[Paired receipts](play.json.gz)

Both players received their own simulated images after a matched preparation.
The runtime uses the same public observations and bounds as landing.
A separate compiled reissue reconstructs commands, joint positions, encoder
reads, body estimates and contacts on each film. The score checks observed
prefixes through the first changed command, expiry, actuator receipts,
camera timing and independent timing shifts. Movement totals here cover
the active player's full motion. The fixed-film diagnostics use pitch only.

**No advancement.** On 12 fresh offers each player earned 16 powers,
12 openings and four pairs. The sum of per-offer timing minima was 15
for both. Both scored 13 at 50 mm with minimum sum 13. Measured rapid
turns increased 11 → 12, issued 16 → 14. No hold activated either player.

One new pair (182811) gained 38.38 → 45.27 mm on its second rise.
One old pair (182802) fell 45.44 → 42.91 mm. Both were .64 material.
The gain survived only the nominal offset of 13. On 182802, landing
scored the pair on six offsets and the new controller on five. Each
player scored 201 powers summed over the full timing grid. The offsets
are repeated measurements of the same trajectories.

On the 11 offers with a second eligible encounter in both arms, second
speed rose 160.6 → 166.6 mm/s and rise 37.83 → 38.86 mm on average.
A descriptive check of the 11 paired rise changes found nine positive,
including one of just 0.014 mm. Removing the largest leaves +0.44 mm
on average. The improvement is small, with one lost pair and an extra
rapid turn. Retain the existing player. A useful next test would vary
opening lift and contact timing jointly while protecting second rise
across offsets.

## Reproduce

[Tests](../../tests/test_wrist_reversal.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) from
the repository root. Check the provided artifacts first. Regenerate in
a separate copy with only the three protocol Markdown files retained in
the CL1828 directory. Keep the earlier studies. The two play commands
require the follow-up screen to pass. A temporary copy of the compiled
motor changes only the rate readout for independent simulation.

```sh
sha256sum --quiet --check artifacts/cl1828_wrist_reversal/files.sha256
.venv/bin/python -m pytest -q tests/test_wrist_reversal.py
```

```sh
.venv/bin/python -m scripts.continual.wrist_reversal_fit
.venv/bin/python -m scripts.continual.wrist_reversal_screen
.venv/bin/python -m scripts.continual.wrist_reversal_results
.venv/bin/python -m scripts.continual.wrist_reversal_distance
.venv/bin/python -m scripts.continual.wrist_reversal_room
.venv/bin/python -m scripts.continual.wrist_reversal_transfer
.venv/bin/python -m scripts.continual.wrist_reversal_play
.venv/bin/python -m scripts.continual.wrist_reversal_play_score
.venv/bin/python -m pytest -q tests/test_wrist_reversal.py
```

Final receipts total 547.49 CPU seconds including generation and independent
verification. This excludes earlier studies, debugging and tests. Times vary
across runs. No changes to the standard player, launcher, hardware or safety.
