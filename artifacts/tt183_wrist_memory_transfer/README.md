# TT183: transferring earned wrist-practice motor memory to the original arm

The final wrist-assisted practice bank produced **99 actual returns**, versus **95** for the paired stereo-only practice bank and **84** for the original starting bank, on 16 assigned continuous games. The wrist-specific difference was +2 returns in each fixed eight-game block. This is a small, mixed transfer result: both practice banks scored below the original on the reserved second block; wrist versus stereo had five winning games, five losing games and six ties. Neither transferred bank rescued an exactly shared incoming ball, and both lost an opening the original bank returned. The result does not establish a general wrist-training advantage or a receiving skill above 95%.

## Source experience and migration

The source was the already completed TT93 paired 24-game live course on its open-bracket arm. Both conditions began with the same original CARRY bank, home, launches and opponent draw law; stereo practice earned 188 returns and wrist-fused practice 187. TT183 performed no further source practice, selected no intermediate checkpoint and changed no fitting procedure. It loaded the final `stereo-step-24.npz` and `fused-step-24.npz` from `artifacts/tt93_open_wrist/live/`.

Each final bank has true motor serial 72 (initial serial 48 plus 24 completed source games) and 768 retained motor memories. Every retained row comes from those actual 24 source games; source acquisition had evicted the older CARRY rows. Source checkpoint hashes, row digests and complete practice-history custody are in `protocol.json` and `summary.json`.

The transferred representation is the ordinary 16-dimensional normalized query: six visual position/velocity components, five joint positions and five reference-lag components. Each answer is an ordinary 21-by-6 issued-reference sequence with its original earned tag. All arrays and tags migrated exactly, with no learned feature, body-coordinate or reference transformation. The source MPC file is byte-identical to the current ordinary MPC (`6dbe7ceaec3e55b6c907b65168e792186c483dad15b4360d2777f0d96bae0ef8`), and the initial home is exact. `migration-preflight.json` records this zero-step check.

Only the earned states/goals/tags and true serial migrated. The source fixture, wrist calibration, fusion readout and sensor implementation were neither imported nor instantiated in the test. All test games used the original stock arena (23 bodies, 110 geoms, no TT93 fixture geoms), exterior left/right RGB at 30 Hz, joint control at 60 Hz, the ordinary optical estimator/controller and the original continuously random physical opponent. Wrist pose and render hooks raised if called; they were called zero times. This uses the original stock model, including any original unused camera housing; it does not claim to remove passive components from that model.

Weights were frozen during the transfer exam. The serial-72 checkpoint was restored before every game, and its normal game counter advanced by the assigned slot; no serial or release identity entered policy features. Every before/after memory digest stayed exact. Source-24 motor candidates were actually nominated 1,375 times by the stereo bank and 1,491 times by the wrist bank, demonstrating that the migrated experience entered the ordinary motor search.

## Fixed course, original control and parity

The historical original control is `artifacts/tt75/forward-only/fresh-stock.json.gz`: 32 complete original-CARRY frozen games, ordinary motor/forward beliefs, cap 240 and search budget 28. The historical passive dense observer was disabled. Its release IDs were already public before TT183, so this is not a claim of previously uninspected historical outcomes. None was used by the source practice banks or listed prior actual wrist/CARRY fitting or scouting.

Before acting, the protocol excluded all 24 actual source practice release IDs and every actual fitting/scout ID from the files listed in `protocol.json`. All 32 historical release IDs survived. The first eight eligible slots were block 1 and the next eight were reserved block 2; no score-based selection occurred. The sealed protocol SHA-256 is `73fafcc7c7b7ea8936b5d5e6d775376ff757ca147173f1bd0b3c8d8a3b42d291`.

A new original-CARRY, exterior-only replay of historical slot 2/release 9060 first reproduced its complete 215 controls and one return. Actions, events, score, placements, searches, memory, motor audit, field ticks, public position/velocity/joint/reference inputs and planner fields except CPU time were exact. It also verified no wrist pass. The other original-control rows remain historical; they were not all rerun. Each new source-bank point used a fresh arena/renderer and the same original configuration. Conditions ran serially, stereo then wrist on even slots and wrist then stereo on odd slots, in one nice-4 worker.

The fixed advancement rule was: run block 2 only if wrist scored strictly more than both original and stereo in block 1, with no more zero-return games than stereo. Block 1 scored 47 wrist, 45 stereo and 27 original, with two zeroes for each practice bank, so block 2 ran automatically. There was no checkpoint, radius, gain or threshold search. Slots 16–31 remain unrun by TT183.

## Actual physical outcomes

All 16 assigned games in each condition ended naturally, with no cap truncation. The original condition is the historical control described above.

| Slot | Release | Original CARRY | Stereo-practice memory | Wrist-practice memory |
|---:|---:|---:|---:|---:|
| 0 | 10544 | 0 | 0 | 0 |
| 1 | 10339 | 5 | 8 | 11 |
| 2 | 9060 | 1 | 5 | 1 |
| 3 | 15541 | 4 | 2 | 3 |
| 4 | 12192 | 7 | 19 | 3 |
| 5 | 9508 | 2 | 1 | 19 |
| 6 | 14442 | 0 | 0 | 0 |
| 7 | 5335 | 8 | 10 | 10 |
| **Block 1** | | **27** | **45** | **47** |
| 8 | 4317 | 5 | 0 | 0 |
| 9 | 14429 | 16 | 8 | 20 |
| 10 | 3527 | 2 | 2 | 2 |
| 11 | 5463 | 15 | 15 | 13 |
| 12 | 12246 | 2 | 6 | 3 |
| 13 | 13344 | 5 | 14 | 6 |
| 14 | 7738 | 0 | 0 | 0 |
| 15 | 7398 | 12 | 5 | 8 |
| **Reserved block 2** | | **57** | **50** | **52** |
| **Total** | | **84** | **95** | **99** |

| Measure | Original | Stereo practice | Wrist practice |
|---|---:|---:|---:|
| Zero-return assigned games | 3/16 | 4/16 | 4/16 |
| First actual opportunities returned | 13/15 | 12/15 | 12/15 |
| Later actual opportunities returned | 71/84 | 83/95 | 87/99 |
| Largest point in this cohort | 16 | 19 | 20 |

Release 7738 produced no actual incoming opportunity in any condition. It remains an assigned zero-return game; only the actual-opportunity denominator excludes its nonexistent first offer. The maximum of 20 is a cohort maximum, not a new project record.

All 15 available opening arrivals exactly matched the original's native far contact, near-table bounce and upstream receive-line records, including times. Across 17 exactly shared arrivals between stereo and wrist there were zero payment flips in either direction. Each transferred bank versus the original had 16 exactly shared arrivals, zero rescued payments and one lost payment (the common opening on 4317). These are evaluator-only physical comparisons; no native positions entered the actor.

After an arm changes its return, the subsequent physical opponent trajectory normally changes. Those later branches and their full continuous return totals are valid policy outcomes, but their difference is not a collection of identical-ball rescues. The wrist bank's +4 over stereo therefore measures this cohort's continuous trajectory endurance. Its larger pooled total also coexists with the extra opening loss, weaker reserved-block totals than original and substantial per-game reversals (for example, 9508 favors wrist 19–1 while 12192 favors stereo 19–3). One paired source-practice cohort and 16 historical test draws cannot isolate a broad benefit of wrist-assisted training.

## Receipts, costs and reproduction

`paired.json.gz` retains every new point's actions, events, actual placement records, public observations, stereo image hashes, exact loaded-row checks, memory digests, nominee provenance, forbidden-wrist checks and clocks. Its SHA-256 is `13727020a945001d6c01435f3c8d1bef7f80be32855224f6dde72025a5275616`. `summary.json` independently recomputes scores, official event audit, source pins, frozen migration, original opponent draws, actual camera cadence, advancement arithmetic and shared-arrival payment comparisons.

The new native work was 21,871 control ticks, including the 215-tick original parity point and both banks' 32 actual test points. It used **677.380 CPU seconds / 793.161 wall seconds** in one nice-4 worker. These evaluation clocks include setup during the run; source-practice cost and historical original-control cost belong to their earlier studies. They are not an efficiency comparison with TT75.

To recompute the independent report without new native steps, from the repository root:

```sh
PYTHONPATH=.:src /workspace/Fly-Connectome/.venv/bin/python \
  -m scripts.experimental.tt183_transfer_report
```

`scripts/experimental/tt183_wrist_transfer.py` contains the sealed migration checks and native runner. It refuses an existing assessment rather than selecting or overwriting one. No further training or remaining-course evaluation is part of this receipt.
