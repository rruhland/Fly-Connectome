# TT469 · Independent reliability test of the physically defensive opponent

The wider-interception TT463 opponent sometimes made a sound native paddle contact but could not find a prepared normal departure. TT467 earned one additional genuine matched defensive return during commissioning by varying the outgoing pace/depth, without relaxing receiver reach or moving the ball artificially. TT469 tests whether this optional rule changes the chance of an **actual physical answer to a legally landed arm return** in ordinary independent live play.

The conditional probability counts a legal return exactly once, including a stroke that wins because the far opponent fails. Its numerator requires the far blade to move physically, contact, and legally land the actual ensuing reply. The unearned initial feed, illegal own returns, and absent deliveries are not the denominator. Openings that never made a legal far-table landing are distinguished from an actual legal opening feed that the opponent did not return.

Identical measured starts, frozen TT458 arm controller, per-leg independent random requests, and native court and score rules are used in both versioned roles. Compact and laterally widened games are balanced. The 256 starts, and both separate 128-game reserves if either side has fewer than 400 actual legal arm returns, were fixed before any outcome. The independent TT464 primary and reserve release measurements, physical fingerprints and RNG streams were excluded without consulting the TT464 scores. Both roles play a full, unchanged block before deciding whether another is necessary. That choice examines denominators only, never a score or estimated reliability. No tuning occurs on these starts.

The paired ledger calls a rescue exact only if the actual incoming events and every signed near action still agree through the common legal near award. Later receipts after an earlier departure change are genuinely played but are not described as matched. Variation uses actual later bounce position and ball speed rather than the target lottery. Game-level bootstrapping and per-shot Wilson uncertainty are reported separately.

Use the repository's single-thread CPU environment. `python -m scripts.experimental.tt469_defensive_reliability run --cores 0 1 4` resumes at a completed native pair. `report` and `confirm` read those completed physical points. Both candidate law and baseline are explicitly labeled; no historical benchmark default is silently replaced.

## Results

**Both versions answered 446 of 451 legal arm returns (98.89%).** Neither met the 99% point-estimate threshold. The fixed primary sample supplied the full exposure in both roles, so the reserves were not opened. There were 256 complete native points per role and 2,322.37 CPU seconds total. Game-level resampling gave 97.89–99.77% and shot-level Wilson 97.43–99.53%. The paired estimate was exactly zero on this sample. Of 451 truly identical prior legal arm landings, there were zero changed far outcomes, including zero newly answered and zero lost. All five actual unreturned legal shots bounced short and then ended by second bounce. Three of those were also on an outer lateral side. The original point decision stayed intact.

| Measured full-game performance | TT463 | TT467 |
| --- | ---: | ---: |
| Compact legal arm returns answered | 298/300 | 298/300 |
| Lateral legal arm returns answered | 148/151 | 148/151 |
| All physically delivered far balls | 680 | 683 |
| No delivered opening | 22 | 19 |
| No legal initial feed at all | 15 | 15 |
| Legal initial feed, no far answer | 7 | 4 |
| Byte-identical complete matched points | 252/256 | 252/256 |

All lateral/depth/speed quantiles of the 446 actual replies to earned legal returns were identical, as were the short/middle/deep outcomes. The extra defensive module attempted seven times and committed four. All four yielded genuine legal powered far deliveries. Three (`9547`, `9183`, `9333`) were added replies to the already legal **initial** measured feeds, not replies to an earned arm shot. The other activation (`8661`) changed how an already answered arm shot was returned, but did not create or lose its legal reply. The first actual new opening was replayed independently through the whole native referee with zero CAD penetration, comparing 0 to 1 far deliveries on `9547`. The original 15 unplayable launches were all retained.

Conclusion. Keep the demonstrated wider choice of defensive replies available if initial opening supply is important. Do not promote TT467 as an improvement in the opponent's reliability on the arm's earned legal strokes or claim the 99% target. This panel used standard compact and lateral request profiles, not a fresh TT381 high/low calibration.

The commissioning positive `10388` also passed a separate timed arm-geometry audit starting from the **actual** physically issued far separation, not the forecast. It crossed the same positive finite-blade patch with a 15.15 mm radial offset and a 17.71 mm CAD reserve.

[All native complete-game action tapes](complete-native.json.gz) · [Primary statistics and matched ledgers](results.json) · [Paired intervals and actual fallback attempts](paired-activation.json) · [Fresh CAD proof](native-first.json) · [Commissioned actual physical reach](commissioned-actual-reach.json)
