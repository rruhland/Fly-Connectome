# TT516 · Practice a recurring error on the original direct arm

## Question

Can the original TT503 camera-to-joint controller learn when an earlier, body-coupled face build repairs a legal-return deficit without spoiling the many balls it already returns? We first purchase causal action-effect evidence from physically matched attempts, then test a frozen public readout. These paired attempts are **practice and supervision**, not a demonstration that one continuously updating arm learned on its own.

## Play and provenance

- Near arm is the unmodified phased TT503 base unless a direct TT511 composition is enabled. Both sides use the verified TT510 fast physical backend and unchanged TT478 physical opponent. The ball is never relaunched within a point. The acquired movement changes the instantaneous full joint target under current public stereo, encoder/target feedback and actuator bounds. It does not queue a stroke or ask a planner. The additive target's transverse displacement bound is not a bound on the total adaptive blade motion.
- `protocol.json` fixes 40 previously executed routes and six new unselected stock starts, four encountered later parents with five assigned physical opponent requests each, plus 16 separate normal starts and a continuation reserve. A training family changes a far request at one prespecified later leg after a genuine earlier score. It neither edits ball state nor retries failed requests. A full parent is withheld in one family and eight natural targets are separately withheld. They do not choose the learned effect model. The complete fresh roster stays sealed unless held physical evidence supports deployment.
- `stock-corpus.json.gz` contains exact stock control, event and placement tapes, public cue data, public outgoing optics where recorded, plus native audit labels. Reused certified TT512 stock rows are explicitly marked and their omitted outgoing observations remain missing. The stock risk cue uses four coarse quantities from actual visual/body observations: current projected forward and upward closing terms, transverse residual, and available approach clocks.
- `contrast-protocol.json` fixes alternative execution order in each state, governed by the stock census alone. The zero-dose control goes through the same direct code path, starting from an exact replay of the prescribed prior prefix. `contrasts/*.json.gz` retains both the actual signed commands and motor response at each clock, measured outbound motion, official legal and far-answer evidence, native geometry solely for audit, and failures. Each suffix runs to native termination or settles the next own receipt after a real far answer, subject to the registered 240-clock censor. The original own awards remain part of the record.
- Reward credits every true own legal return, including a winner on which the opponent never answers. The far reply and the next own legal return are separate outcomes. Different downstream incoming trajectories are **not** called physically matched. No requested-but-undelivered shot is counted as an arm fault.
- Commissioning uses two natural touched-short failures per width, one long failure and a paid control per width where available. A restricted `-.02` composition is diagnostic on long/paid contacts only. The routine doses are `+.04` and `+.08` radians around the full instantaneous direct pose. The chosen direction is not assumed to increase speed, height or score in every body state.

## Reproduce

From the repository root, using the project environment:

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
python -m scripts.experimental.tt516_practice_corpus course --cores 2
python -m scripts.experimental.tt516_tilt_trials course --cores 2 4
python -m scripts.experimental.tt516_tilt_learning
python -m scripts.experimental.tt516_practice_report
python -m pytest -q tests/test_tt516_recurring_error.py
```

Completed tapes are reused on resume. The executable/protocol pins detect changed sources.

## Result · real repairs, no deployable selector

The contrast course finished all **48 assignments**. Forty-seven exact physical receipts settled under stock and both positive doses. The last assignment, `13313/1`, never arose because the arm faulted on the previous playable ball. This is not an opponent no-feed. The broader stock census separately had one point with no playable feed. All 20 assigned nearby-family far requests produced distinct actual received trajectories, but only five were stock failures and none was a recurrent touched-short fault. Nearby requests do not reliably reproduce the parent's deficit.

| Paired physical panel | Dose | New legal | Lost legal | Legal, before → after | Far answered, before → after | Following own legal, before → after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All 47 | +.04 | 7 | 8 | 28 → 27 | 28 → 26 | 22 → 21 |
| All 47 | +.08 | 6 | 9 | 28 → 25 | 28 → 25 | 22 → 20 |
| 27 natural targets | +.04 | 5 | 5 | 13 → 13 | 13 → 13 | 10 → 10 |
| 7 release-held natural targets | +.04 | 1 | 1 | 3 → 3 | 3 → 3 | 3 → 3 |
| 5 targets from one release-held family | +.04 | 2 | 0 | 2 → 4 | 2 → 3 | 1 → 1 |
| 4 commissioning long/paid targets only | −.02 | 1 | 0 | 2 → 3 | 2 → 3 | 2 → 2 |

- Three known-development touched-short repairs at +.04 (`5562/6`, `8618/1`, `12979/5`, zero-based leg) were each powered and followed by another legal return under original TT503. Their observed forward-velocity changes were −1.14, +.25 and −.006 m/s, with upward changes +1.06, +.32 and +.31 m/s. The two long-fault branches that paid at +.04 do not support a universal “add forward speed” rule either. One commissioned long fault, `15571/3`, benefited from −.02; its role remains diagnostic.
- On held natural paths the exact lateral long failure `4474/3` became legal, was physically answered, and was followed by an unassisted own legal return. The exact compact control `12675/2` lost its previously legal and answered return and its original next legal return. Both changes count. These are brief matched native continuations on preassigned archived arrivals, **not unseen full-game results**. The two legal gains on the withheld 5907 family both drew powered replies, neither paid the next own ball, and they share one parent. One original paid receipt in the same family stayed legally paid after correction but did not draw an answer, explaining why four actual legal returns yield only three continuations.
- The +.04 body effect was real but not a pure pitch change. Same-time blade-center transverse shifts at contact on the three short saves were about 66, 6 and 3 mm. The known-development spoil `8657/0` shifted about 52 mm and is close to the successful `12979/5` on the four pre-action cues. A local nominal target constraint does not stop the base readout from responding to the resulting changed controls/references/body state. These observations do not independently identify which feedback path caused the subsequent spoil.
- The course deliberately enriched failures. Stock actually earned 226/270 returns in the 46 complete ordinary stock first points, with 30 touched-short, six touched-long, and eight other actual faults. The stock classwise short Brier error was .105 using the four-cue leave-release fit versus .100 using the leave-release frequency alone. In the selected 27 natural contrasts +.04 repaired 3/10 short and 2/4 long but spoiled 5/13 legal controls. Standardizing these selected, within-class effects to the stock marginal mix is an illustrative negative check (about −.28 legal returns per receipt), not a whole-game forecast. It assumes no effect in the untested natural “other” class and cannot correct selection within a class.
- The sealed effect readout trained only on practice parents, including computing its ordinary prior from the stock census with validation parents removed. It rejected the local stock-risk predictor in favor of class frequencies and abstained on all 12 held natural/family receipts with actual cues. Thus it earned neither a new result nor evidence of safety under intervention. **No fresh complete streak was played**, no new controller is promoted, and no online-adaptation or typical-game claim follows. The 16 allocated fresh starts stay unopened.

## Work and next discriminant

The audit independently rechecked all 47 zero-dose signed command suffixes and referee outcomes. It records 145 actual branches, 98 settled nonzero contrasts, 15,699 suffix controls, 223 s of suffix CPU, 286 s of exact-prefix CPU, and 462 s of stock/family capture CPU. The physical contrasts cost about 5.2 CPU seconds each with the shared prefixes, or 9.9 CPU seconds each including the separately reusable stock corpus. Ten previously audited stock captures were reused. Time spread depends mainly on how far into the real point the assigned ball occurs.

Do not increase dose or tune this four-number gate. A meaningful new test is to decouple the original field's reference feedback from the added motion and measure whether the already demonstrated correction survives without the paid losses. The signed/reference records are sufficient for that separately scoped mechanics comparison. Preserve both effect and legality; improved target geometry alone would not justify new full games.
