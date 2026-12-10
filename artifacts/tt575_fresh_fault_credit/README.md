# TT575 — Fresh test of learning from current faults

**Direct fault updates helped aggregate score on these fresh starts, but neither learner improved typical play or preserved its own old repertoire.** Do not promote either endpoint or treat paid-only as superior based on the earlier roster alone.

## What was tested

Before opening either condition's earlier TT574 results, the [sealed protocol](protocol.json) registered 24 distinct, previously unused measured launches in chronological order, alternating compact and lateral exposure. Sixteen separate unseen releases were reserved for natural win/no-feed carry. All three independent physical actors use the same TT571 balanced starting checkpoint and potential random draws for each matched stream/point/optical receive ordinal. An actual change in its score-driven action estimates can change the available choices or the later physical balls. This is not exposure to recorded fixed feeds after the opening. No launch is selected by performance or replaced.

All-label carries every actual aligned current positive or zero public score and the existing following-score term. Paid-only carries the same labels except a fault on the current return does not update it. It still uses a paid current return's lower target when the following genuine receipt faults. Both update after complete natural points. Frozen allows identical exploration but no update. A legal unanswered winner earns one; a service or unavailable next ball is not a failure label. Each actual whole point runs once per arm. Neither the actor nor the updater consumes hidden contact, internal events, or a private opponent state.

## New chronological streaks

| Role | Legal / physically answered | Median | Best uninterrupted | Playable opening faults | Score labels used |
|---|---:|---:|---:|---:|---:|
| All-label carried | 112 / 110 | 2 | 21 | 7 | 136 |
| Paid-only carried | 83 / 82 | 2 | 16 | 7 | 83 |
| Frozen, same exploration | 97 / 96 | 3 | 16 | 6 | 0 |

All-label beat paid-only on four streaks, lost one, and tied 19. It beat frozen on five, lost four and tied 15. Both active arms lost one opening that frozen paid and repaired none of frozen's opening faults. All had the same pre-update first point including signed signs, public windows, native events and placements. Reconstructing the allowlisted public labels and both ridge histories replayed every saved final state. Each role encountered 24 assignable genuine current arm faults. Paid-only still used 17 paid labels with a following fault, and all-label used 17 such labels on its own actual different trajectory. Total assisted exploration windows were 21, 15 and 16. No entire streak lacked a playable opportunity. [Full scores, assignment proofs and uptake](results.json)

The principal fresh gain was 3→21 on release 8601. The first 68 signed controls and optical decision cue matched. At the same first optical cue, both exploitation choices used the same potential draw. Paid-only kept the unchanged law (paired estimated gain .049); all-label chose the paired law (gain .187). Both still paid the first and next balls. This is a difference in actual full continuation following learning, not a matched opening fault repaired. On 12818, both paid the same fourth incoming ball, but only the all-label path paid the following ball (whole streak 4→10). Its learned action change at clock 353 was in the other direction, from the paired correction back to unchanged.

On TT574's retrospective TT571 roster, all-label had 89 while paid-only had 108. The reversal in totals here and unchanged median show that dropping or including direct negative updates is not a reliably better complete policy. Across both 24-start rosters, all-label yields 201 versus 191 legal, longer on 10 cases and shorter on four, with 34 ties. A few long gains/losses dominate that aggregate. The findings support keeping physical fault evidence available for learning experiments, not any claim of lasting skill improvements by this update rule.

## Older capability, with exploration and updating disabled

| Learner checkpoint | Legal / median on same 12 older streaks | Older payable opening faults |
|---|---:|---:|
| Unchanged TT553 | 161 / 9 | 0 |
| Shared balanced initialization | 55 / 2.5 | 2 |
| All-label final | 34 / 2.5 | 2 |
| Paid-only final | 25 / 2 | 2 |

Every old score was physically answered. Both endpoints shortened five past streaks against their own already weaker initializer, and neither added or repaired an old opening failure. Relative to TT553, each shortened nine and lost two previously paid openings. Current-fault filtering did not make this transfer safe. [Individual old scores and exact endpoint proofs](retention-results.json)

## Reproduction

Use one BLAS/renderer thread and the usual EGL native settings. `python -m scripts.experimental.tt575_fresh_fault_credit seal` checks the fixed allocation. Run `play --role all`, `play --role paid`, `play --role frozen` on separate allowed cores, then `report`. Replay each actual terminal model with `retention --role all` and `retention --role paid`, then `retention_report`. The signed physical point streams and complete chronological RLS states are saved individually. Native checking in the report is an independent scoring audit, not an updater input.
