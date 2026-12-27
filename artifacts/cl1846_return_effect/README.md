# CL1846 · Where a late correction actually helps

[First protocol](PROTOCOL.md) · [Exploratory follow-up](DIRECTION.md) · [Readout](../../scripts/continual/return_effect.py) · [Tests](../../tests/test_return_effect.py) · [Checksums](files.sha256)

**Keep the current player.** The proposed joint correction allowing time to move lost two returns. Learning from the arm's own measured movement did worse on early forecasts than retaining a fixed fit. An exploratory fixed-time correction for a ball projected below the blade center saved six follow-ups without losing any in 408 matched decisions. It increased rapid turns and jerk per speed.

![Every changed award by side of blade and signed cue height shift](heights.svg)

## Matched native interventions

[Trials](trials.json.gz) · [Results](results.json) · [Physical diagnostics](diagnostic.json)

Start with the 180 CL1829 gradual, 113 CL914 carry and 115 CL1102 original follow-ups studied in [CL1837](../cl1837_after_bounce/README.md). Same original fourth-read proposals, assisted optical track, public joint observations and references. CL908 used prior demonstrations. The new readout uses no training teacher, hidden physics, search over movements or backpropagation. Look for a falling leg, rising pair and fresh plausible rising packet. The forecast must stay above table height at the return plane. Allow another pair if the first rise failed. There were 341 decisions, none recorded before the bounce. CL1102 start 13 leg two now acted on read 17 after the actual bounce on read 14.

Fit the tracking error on eight increments of joint reference per joint on disjoint CL909. Project the optical arrival to the moving blade using the camera-derived arm model. With a predicted offset over 65 mm and five reads left, make one bounded linear estimate of five position changes, five drive changes and a possible time change, aiming inside 37 mm while preserving depth and targeting a nominal midtable departure. The time variable affects local linearization. Commands consist of smoothed displacement and drive pulses on the existing clock.

Reissue each changed stroke in native physics, match original commands and encoder prefixes, and independently reconstruct decisions and updates. Each adapting history uses its own reissued nominal movement measurements through the original public deadline or last available read. Subsequent incoming states remain historical. No opening changes or streak credit. Stable means legal at nominal and ±1 mm shifts at the cue, commands fixed. Add six intermediate shifts when nominal awards differ. These probes are correlated. Jerk normalized by RMS speed in s⁻² and rapid reversals per second use common matched windows on the 85 affected arrivals. A rapid reversal follows another within three reads with adjacent magnitudes above .001.

| Readout | Hits | Legal | Gains / losses | Net after best start removed | Stable | First six per panel | Measured jerk / speed | Rapid / s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical | 366 | 336 | 0 / 0 | 0 | 312 | 41 | 493 | .854 |
| CL1837 filtered | 371 | 341 | 6 / 1 | +4 | 317 | 42 | 498 | .735 |
| Carry | 362 | 334 | 3 / 5 | −3 | 313 | 42 | 504 | .794 |
| Frozen | 363 | 333 | 3 / 6 | −4 | 313 | 42 | 503 | .834 |
| Cold | 361 | 334 | 3 / 5 | −3 | 311 | 42 | 510 | 1.092 |
| Restore each game | 363 | 333 | 3 / 6 | −4 | 313 | 42 | 504 | .814 |
| Wrong axes | 361 | 335 | 3 / 4 | −2 | 313 | 42 | 508 | .735 |
| Fixed time | 364 | 338 | 6 / 4 | +1 | 317 | 42 | 508 | .834 |
| Preserve drive and exit target | 370 | 341 | 5 / 0 | +4 | 318 | 42 | 523 | .914 |
| Reverse change | 351 | 322 | 0 / 14 | −14 | 305 | 41 | 488 | .258 |
| CL1837 tangent at new cue | 371 | 340 | 5 / 1 | +3 | 316 | 42 | 496 | .814 |

The last five comparisons reuse the carry learner's weights, with axis exchange in the wrong control. On 252 matched first-five forecasts against historical encoders, MAE in mrad was 6.852 carry, 6.606 frozen, 6.605 restored, 8.158 cold and 13.458 wrong. On the 35 interventions with blade contacts under both carry and ordinary, estimated change in approach timing missed by .333 reads versus .200 assuming no shift. Mean vector error in predicted departure change was 1.841 m/s versus 1.867 assuming no change. Thus even the direction of improvement over a simple prediction was inconsistent. **Reject the primary movement and the new learning claim.**

## Which side of the blade?

[Paired trials](direction.json.gz) · [Scores and instruction by panel](direction.json) · [Code](../../scripts/continual/return_effect_direction.py)

After seeing six gains below and four losses above center with the fixed clock, froze the CL909 fit. Require a predicted residual inside the 76 mm radius. Filter the revised commands before final drive using the CL1837 minimum second difference rule. Apply only below center. The other side is a separate control.

| Choice | Corrections | CL1829 | CL914 | CL1102 | Stable | Issued jerk / speed | Measured jerk / speed | Measured rapid / s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 0 | 156 | 89 | 91 | 312 | 449 | 530 | 1.088 |
| Below | 14 | 157 | 92 | 93 | 318 | 487 | 552 | 1.317 |
| Below unfiltered | 14 | 157 | 92 | 93 | 318 | 499 | 564 | 1.202 |
| Above | 14 | 155 | 89 | 88 | 311 | 426 | 559 | 1.202 |
| Above unfiltered | 14 | 155 | 89 | 88 | 311 | 441 | 548 | 1.145 |

Motion here uses the 28 common affected windows. Gains survived best-start removal at +5. Five of six saves were legal at all nine heights. One, CL914 start 10 leg two, rose from 3 to 4 of 9. CL1102 start 13 leg two turned an untouched shot into 9 of 9. Learning which side to allow from net raw effects on the other two histories always chose below. Exchanging associations always chose above. The fixed rule is identical to this learned choice. All three panels informed the hypothesis, so no independent benefit from learning is established.

## Active games and carried effects

[Protocol](DIRECTION.md) · [Reissue index](games.json.gz) · [Scores](games.json) · [Exchange](exchange.json) · [Runner](../../scripts/continual/return_effect_games.py)

On disjoint historical CL930 original live-1 starts, the launch limit bound at index 18. **18 of 24 completed** in order through arm fault. Reissued 15,650 original and 19,932 candidate commands from public receipts, optical measurements and joint feedback. Nine games had identical commands. The other nine ran from the beginning with fresh simulated camera feedback and the responsive opponent. Matched commands and observations up to the first changed write, matched incoming contact and bounce, checked every award against native events. No separate second physical replay of those games. No sealed or qualifying play, player update in the repository, or hardware test.

| Player | Legal returns | Median | Zero | First six | Offers | Issued jerk / speed | Measured jerk / speed | Measured rapid / s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 132 | 5 | 1 | 38 | 150 | 1871 | 948 | 3.666 |
| Below only | 173 | 6.5 | 1 | 38 | 191 | 1896 | 964 | 3.712 |

No opponent misses or fallbacks. Both issued rapid rates zero. Five games longer, one shorter. Changed scores at zero-based starts 6, 8, 9, 10, 15, 16 were respectively 13→26, 20→28, 16→24, 11→17, 2→11 and 12→9. Net +41, arithmetically +28 removing start 6. **Only two direct saves on the first changed offer, no direct losses, +39 later.** Motion over whole games includes different incoming shots.

The signed stroke ran four times in three games. It directly saved follow-up 13 at start 6. All eight subsequent first differences came from the existing read-four scalar adjustment, learned from the player's own changed optical history. At start 15 the late stroke also changed that same saved offer. After scoring, exchanged only the incoming scalar gain at each start. On every later changed game this sufficed to match past the original first difference in both directions. The ordinary player with the candidate gain reproduced all candidate writes at 8, 9, 12, 13, 16 and 17. Restoring the original gain to the candidate reproduced the original games at 8, 12, 13, 16 and 17. Partial matches receive no new outcome credit. Removing a score does not remove its training effect.

Both motion checks failed and the roster is incomplete. No reliable general improvement established. The next useful test would independently control the old gain across games after one saved shot, and compare fixed versus carried scalar updates on new starts with motion limits.

## Reproduction

Use the repository root at table-tennis revision `be8351290` with these additions. For regeneration in a separate copy retain only both plans and this README under the new artifact folder. Recorded CPU times affect digests. The active prefix can change with processor speed. The final evidence test checks the released cutoff.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1846_return_effect/files.sha256
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_return_effect.py

# Regeneration in separate copy
taskset -c 3 .venv/bin/python -m scripts.continual.return_effect_native
taskset -c 3 .venv/bin/python -m scripts.continual.return_effect_score
taskset -c 3 .venv/bin/python -m scripts.continual.return_effect_direction native
taskset -c 3 .venv/bin/python -m scripts.continual.return_effect_direction score
for stage in diagnostic games games_score exchange
do
    taskset -c 3 .venv/bin/python -m scripts.continual.return_effect_${stage}
done
```

16 tests passed. Recorded CPU seconds total 473.69 using unrounded values. Primary 126.24 + 6.01, side 36.12 + 2.95, diagnostic 1.01, games 276.04 + 6.26, exchange 7.34, scoring check 8.30 and two test runs 3.43. Excludes brief inspections, checksums and serialization after internal timestamps. Usage unknown.
