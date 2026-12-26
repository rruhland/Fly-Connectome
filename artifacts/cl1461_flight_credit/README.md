# CL1461 · How much of the earlier performance survives today's scoring?

[Protocol](PROTOCOL.md) · [Replay budget amendment](AMENDMENT.md) · [Grader](../../scripts/continual/cl1461_credit.py) · [Tests](../../tests/test_cl1461_credit.py) · [Results](results.json) · [Solver reference](reference.json)

**On the first CL598 updating tape, ten consecutive powered strikes survive after removing the first contact.** Reissuing the archived commands in the native 480 Hz court reproduced every event, flight rise and termination time. Pre-contact normal speed at the ball was .096–.355 m/s and rise .166–.282 m for the ten later strikes. They also fit the current 76 mm center radius. Maximum issued change was six counts, displacement 25 counts. So grading alone cannot account for the old scores.

## Compare the measures

[CL598](../cl598_side_transfer/README.md) counted consecutive qualifying flights from the initial collision, including passive flights. TT1060 checked approach and launch speeds, clean face, contact duration, separation, time airborne and rise. Today's run begins at the second contact and requires at least 45 mm rise and more than 50 mm/s upward paddle speed on every strike. The common rise-only measure starts at contact two and omits speed. Missing apices count zero. Each older arm had four drops.

| CL598 policy | Old flights | Rise only | Estimated power before impact | Estimated power overlapping impact |
|---|---:|---:|---:|---:|
| Table inverse updating | 42 | 38 | 25 | 35 |
| Same inverse frozen | 34 | 30 | 29 | 27 |
| Empty inverse updating | 22 | 18 | 0 | 1 |
| Updating without extra steering | 37 | 33 | 28 | 31 |
| Stationary | 8 | 4 | 0 | 0 |

The last two columns use recorded 60 Hz joints and the CL698 rigid transform. Estimate the normal motion at the recorded contact location over the last complete interval before contact or the interval spanning it. Restricting center radius to 76 mm did not change the former totals. On the exact replay the two methods estimated 4 and 10 powered strikes with mean speed errors 74 and 75 mm/s across all 11 contacts. **Neither estimate resolves the online learning advantage under the new rule.** Only the first updating run has exact speed verification. On 32 releases each, CL1434 and CL1420 scored 39 and 25 rise-only vs 33 and 24 powered from archived solver data. The release sets and action windows differ.

## What could transfer?

- **Opening energy.** CL598 used exactly zero initial spin. The aligned stationary first launch speed divided by incoming speed was .794–.874. With updating it was .907–1.030. The exact run lifted at .121 m/s on contact one. On CL1434 and CL1420 median opening speed was −.011 and −.010 m/s, with zero openings above .05 each. Median first rise was 123 and 74 mm. The newer simulations vary x spin independently of drift and apply a sliding impulse on a flexible blade. [CL1439](../cl1439_spin_ambiguity/README.md) removed x spin at fixed motion and rescued 11/12 lost powered seconds on livelier material. These comparisons do not isolate the value of lifting earlier.
- **Information.** CL598 used registered two-view geometry, a static blade survey, a supplied clock and a table-derived signed vertical response. Its extra lateral term added half the observed transverse velocity after a forecast encounter, capped at .08 m/s. This gain was chosen using prior drop experiments. [CL601](../cl601_view_swap/README.md) changed the registered camera pair and survey together, giving 115 vs eight flights across eight matched starts. The successful setup had three early triangulated estimates. The other had none. Assuming accurate registered velocity on today's side view would give the earlier player an advantage.
- **Action.** All updating tapes kept the eight-count step. One reached 70 counts from its first quantized reference, first exceeding 34 on tick 234, after the last contact at step 220. Six seconds of play was possible. The opening motor has a real opportunity to differ even before recovery or expiry.

**Next experiment.** Freeze today's body, optical estimates, stop conditions and caps. Compare the existing opening with a table-derived signed vertical response using the same first available approach estimate. Cross zero and opposite x spins on identical releases. Measure first lift, radius at the second crossing, powered seconds and displaced wins. Keep the later lateral term fixed until the source of any gain is clear. Higher opening energy may increase time to drift off the face.

Run `python -m scripts.continual.cl1461_credit` and `python -m pytest -q tests/test_cl1461_credit.py` from the repository root. Optional `--verify` repeats the single physics replay and checks the transcribed speeds. CPU 12.58 s for that replay, .60 s for the archived comparison. Two tests passed.
