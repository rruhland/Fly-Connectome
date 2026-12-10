# TT525 · Can visible landing margin choose a genuinely better return?

**No.** Compared with the unchanged stock arm, the fixed continuous chooser earns no new return on old release-held matched arrivals. It abstains on all seven real natural receipts. Removing only its guard and acting on the greatest predicted margin still restores nothing, and loses one previously paid return, its powered reply, and its following own legal return. Do not promote or spend the fresh roster.

## What the arm could observe

We measured **signed landing slack** from stereo ball positions and the known legal table rectangle. The label is the smallest signed distance to the far half's near line, far endline or side edge. Legal and own-half referee clocks can anchor an optical sample near the actual landing. A tracked descent crossing the table-height plane supplies a label when no table-award clock exists. Both need a stereo-confirmed outbound reversal. Net-plane clearance is a separate measured label, not the sole optimization target. A far-ball approach, a missing outward reversal, or a camera dropout is not a measured failed launch. Native post-contact position, speed and spin are never inputs or fitted labels.

From the original TT516 natural corpus, 24 independent parent trajectories (12 assigned compact and 12 lateral) were selected by hash with all release-held parents excluded. All stock signed actions, private physical event tapes and placements had to reproduce exactly so the new public image packets belonged to the identical play. This yielded 136 actual receipts including 112 legal returns and 24 faults. Stereo supplied 126 numeric landing labels, including all 112 legal returns and 14 faults. Five more partial visible own-half or long flights supplied only a negative-margin interval. Five had no usable departure and supply no scalar supervision. The stock reissue cost 187 CPU seconds for 13,463 signed controls. No new serve or policy interaction was added to that reissue.

The paired archive is all 48 original TT516 assignments, one of which never arose because of a prior own fault. The other 47 preserve every actual legal, powered and following own outcome for stock and both positive corrections.

| Same-ball archive | Observed signed slack | Observed net crossing | Numeric at both this dose and stock | Actual new returns with numeric both sides |
| --- | ---: | ---: | ---: | ---: |
| Stock | 35/47 | 34/47 | 35/47 | — |
| +.04 | 41/47 | 34/47 | 33/47 | 2/7 |
| +.08 | 40/47 | 33/47 | 34/47 | 3/6 |

Of 119 observed signed margins across all recorded doses (including limited diagnostic negative-dose branches), 118 signs agree with official paid/fault status. This is agreement on the **observed** sample, not a complete optical replacement for the referee. Censoring is material: five of six stock long faults lack a measured landing because the descending trajectory left usable stereo. An official long or own-half verdict with a partially tracked visible outward arc contributes only a nonpositive interval. An actual legal return without a measurable landing has a nonnegative interval. No flight is assigned a synthetic scalar from its official result. A camera-censored real return can still earn 1, and an actual loss still counts, in the separate decision audit.

## Frozen selector and tests

A five-coordinate causal cue preserves the previous four public camera/body dimensions and one signed lateral optical term. Separate small regularized interval regressions fit (1) stock landing slack on the natural public sample and (2) signed slack differences under +.04 and +.08 from genuine same-input alternatives. Matched effects use the interval difference, not a constructed landing estimate. Repeated family receipts have bounded aggregate parent weight. The archived held parents enter neither readout. The prospective decision includes unchanged stock and only considers measured-supported corrections that predict a credible gain. It uses no trajectory-specific identifier or simulator input.

| Leave-entire-release-out numeric RMSE (m) | Fixed readout | Training-mean predictor | Predict no delta |
| --- | ---: | ---: | ---: |
| Stock landing, 126 observations | .281 | .256 | — |
| +.04 change, 27 numeric practice pairs | .320 | .307 | .299 |
| +.08 change, 27 numeric practice pairs | .382 | .340 | .334 |

Five partial natural labels and six/four partial +.04/+.08 practice contrasts augmented the numeric training samples as intervals. Errors above are scored only on numeric observations and do not measure error on unobserved flights. The low-data signed regression does worse than zero, despite most paid receipts supplying a meaningful continuous label.

| Old release-held natural arrivals | Actual corrections selected | Legal | Powered answer | Following own legal | New / lost legal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 0/7 | 3 | 3 | 3 | — |
| Fixed guarded margin selector | 0/7 | 3 | 3 | 3 | 0 / 0 |
| Same frozen expected-margin ranking without guard | 6/7 | 2 | 2 | 2 | 0 / 1 |

All seven real natural targets and the absent target remain in the ledger. The unguarded result selects the best expected margin, including zero, without a new fit or change to any numeric prediction. It was an audit of already executed counterfactual actions, not a test on new games. The separate held family had five actual variants of one parent. The unguarded selector changed two choices, restored none, and left its scores at 2 legal, 2 powered and 1 following own legal.

There were two real selectable natural wins in the archived action set. The highest-mean selector ranked the actually failing +.04 above the actual powered +.08 on `3379/23`. It assigned −.121 m to the real +.04 powered rescue on `4474/3`, so zero won instead. It predicted +.075 m from +.08 on the previously paid `12675/2`; optical slack actually fell .384 m and the arm faulted. The original next own pay also disappeared. The two discarded true gains and the chosen spoil are official outcomes, even when one side of the optical comparison was censored. A less conservative admission rule does not resolve a direction-ranking error.

Do not tune the threshold here or deploy the unguarded choice. Landing slack is useful **after** real practice, but the tested cue does not predict which alternative will improve it **before** acting. Any next experiment should first identify a motor action with predictable achieved blade and departure effects across releases, rather than extracting a new classifier from the same sparsely helpful branches. No newly drawn held receipts, full games, or online adaptation occurred in TT525. The original reserved 16 remain available only to their agreed separate owner.

## Reproduce

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
python -m scripts.experimental.tt525_optical_margin
python -m scripts.experimental.tt525_stock_margin --cores 2 4
python -m scripts.experimental.tt525_margin_choice run
python -m scripts.experimental.tt525_unguarded_diagnostic
python -m pytest -q tests/test_tt525_signed_margin.py
```

[Public matched measurements](paired-optical.json) · [Natural capture](natural-optical.json.gz) · [Frozen model](checkpoint.json) · [Guarded comparisons](comparison.json) · [Unguarded diagnostic](unguarded-diagnostic.json)
