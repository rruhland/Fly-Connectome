# TT439 — revise a direct stroke without replaying the shot

TT437 found two late touched faults on the same acquired practice release for which the identical negative-yaw probe made a legal and powered-answered return. TT439 uses that evidence as a weak action prior. The test is whether a learner can revise its movements when it sees **one** action and one delayed outcome on each actual physical reception. No training ball or point is restored, retried or replaced.

## Design

- Every role has the same G5 direct camera/encoder controller. The learned roles can retain it or add one of six stock-bounded signed adjustments, ± yaw, ± elbow, or ± wrist flex, carried through the current actual receive. It chooses using the causal public approach and body context; there is no trajectory queue or near planner. The actual headroom check uses the same normalized action and joint limits. A same-state G5 readout is logged only to measure whether an actually issued rate differs. It does not step the plant or inform action choice. [Common choices and frozen physical assignments](protocol.json)
- Warm begins with the 21 physically executed TT437 options across three historical reached receipts on one old release, including faults. Cold begins with no recorded outcome. Both use exactly the same feedback, candidate definitions, uncertainty and exploration procedure. Optical/body compatibility controls how much prior evidence transfers, capped at 1.9 effective trials per action. Recent local disappointment makes an exploratory alternative more likely, and an unfamiliar direction can still be tried without treating historical rejection as a future guarantee. [Actual old observations](carried-examples.json)
- Wait for the actual official own legal return and ensuing actual powered reply, or the natural end of the point, before updating the chosen action. Use measured forward travel and a one-plane camera descriptor as a small additional signal. An unseen flight is not a low-height or missing-contact label. A choice made before an incoming ball legally arrives does not update if the ball never arrives. True unreturned noncontact and touched faults are distinguished after the point in the native audit. A training-time referee is not a future-state input to the direct controller.
- The unchanged G5 control and both online learners play all 20 disjoint, newly measured practice launches in the same order. The exercise widens the underlying independently seeded central opponent’s x request from ±.13 to ±.18 m while preserving its native physical solver and legal referee. Each arm runs its *own* full game, so later balls need not match merely because the launch did. A separate 12-launch paired assessment compares frozen warm, cold, archive-prior-only and unchanged G5. Training and exploration are off in that assessment. [Practice assignments](practice-plan.json) · [Held assignments](held-plan.json)

## Actual outcomes

**The old experience produced earlier calendar-time saves, but not more efficient exploration or a stronger frozen player.** Every one of the 108 assigned points ended natively. All matched openings were physically exact, and no early action used a reward before its public event. [Complete results, delayed-credit audit, and exact changes](results.json)

| Cohort, controller | Own / far legal returns | Powered own returns | Median own | Zero / ≥5 |
|---|---:|---:|---:|---:|
| 20 practice, unchanged G5 | 46 / 64 | 44 | 1 | 7 / 3 |
| 20 practice, warm online | 39 / 58 | 38 | 1.5 | 4 / 2 |
| 20 practice, cold online | 40 / 58 | 38 | 1 | 6 / 3 |
| 12 fresh, unchanged G5 | 55 / 67 | 55 | 3 | 2 / 4 |
| 12 fresh, archive prior only | 15 / 27 | 15 | 0.5 | 6 / 0 |
| 12 fresh, warm frozen | 27 / 37 | 25 | 1.5 | 3 / 1 |
| 12 fresh, cold frozen | 46 / 58 | 46 | 1.5 | 3 / 2 |

In practice warm changed 51 real received strokes and cold changed 11. Warm's first actual powered changed stroke took 2.82 seconds of cumulative simulated play, and cold's 57.73 seconds. Both of those were already-paid strokes and are **not** acquisitions. Warm converted the first previously missed exact opening at point 9, after 32.30 play seconds, by an exploratory wrist-flex− change. It added new powered openings at 12060 and 12460 using yaw−. Cold acquired only the shared 12460 opening, at point 18 after 91.83 play seconds. Neither lost a previously paid exact practice opening. Warm's three newly powered openings were its 15th, 34th and 41st real changed receipts, while cold's was its seventh. In the first 11 actual changed receipts per role, cold had one new exact rescue and warm none. This descriptive exposure comparison does not match which balls they encountered.

On the new frozen exam both learners repaired the exact previously touched-fault opening on 9292, warm with elbow− and cold with yaw−. Each lost two previously paid exact openings. The prior alone lost four and acquired none. Full-game totals and medians do not support replacing G5. Actual unpaid untouched balls on the fresh full points were 4 G5, 4 prior-only, 2 warm and 4 cold. Actual touched faults were eight in each role. Fewer noncontacts did not translate to stronger retained rallies. [Warm endpoint](endpoint-warm.json.gz) · [Cold endpoint](endpoint-cold.json.gz)

## Why the old prior overrode too many strokes

Terminal faults were a useful place to look for alternatives but a biased estimate of ordinary neutral competence. The neutral arm is 0/3 in TT437 because those receipts were selected *for failing*. In 168 matched public-cue receptions from older unselected complete G5 traces across 47 launches, the actual unmodified learner paid 123 and drew 121 powered answers. The same body/flight kernel, capped per release, gives ordinary probabilities of legal return of .593, .619 and .602 at the three old terminal probe contexts. None of TT439’s fresh or practice scores enter that check. An old alternate can inform which direction to try when a correction is warranted. Those three faults cannot tell the learner to replace a typically successful neutral action. The separate TT444 iteration tests that distinction with matched opportunities. [Neutral selection audit](archive-neutral-selection.json)
