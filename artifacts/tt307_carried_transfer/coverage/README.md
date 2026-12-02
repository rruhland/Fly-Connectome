# Exact physical receiving audit for TT307

This is a replay audit of the four original TT307 tapes. It is not a new course, a changed opponent or a modified playback policy. Twelve opposite-end measurements form the matched carried-versus-frozen course. Eight other assigned measurements are shared by the two frozen assessments. The opposite-end transformation affects the original measured launch vector only. [TT307 fixed roster](../protocol.json) · [Source measurements and physical qualification](../../tt301_rotated_releases/README.md)

## What was verified

TT286's exact action-only replay reproduces the original native referee events, placements and scores with TT307's original shot vectors, card seeds and fixed TT273 law. Each delivered ball enters the physical ledger. Reported locations use the selected native timed witness, a real paddle touch if there is no selected witness, or the earliest independently witnessed timed patch on the otherwise unresolved actual path. None is moved to an intended target. A legal but spatially unresolved ball, if any, stays in the denominator. The same scan also retains every independent timed patch actually crossed before a native paddle touch or referee termination. Gate paths cut off by real touches cannot be extrapolated into exposure.

The gray regions on the plot have at least two independently sourced stock calibration witnesses at the projected x/height resolution of 10 by 5 cm. A timed crossing is evidence of an actual approaching ball in that region, not proof the moving arm was already there or was capable of reliably returning it. The report separately counts locations paid on any one observed ball and locations paid at least 90% from at least five assigned starts. Later realized balls are conditional on earlier play, so additional exposure in a longer point is not an independently matched treatment effect.

## Results

All **236 legal incoming balls** on the 40 role-game tapes were located from physical evidence. There were 197 native timed-patch witnesses and 39 directly measured paddle touches used as the primary proof. None needed an alternate patch to avoid being left spatially unresolved.

| Paired role | Own returns / legal far deliveries | Legal opening balls paid | Primary supported cells located / paid at least once | No touch / touch fault | Far delivery failures / requests without a legal feed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen on the 12 course starts | 51 / 61 | 7 / 10 | 29 / 26 of 67 | 6 / 4 | 0 / 4 |
| Carried online on those starts | 36 / 46 | 7 / 10 | 25 / 20 of 67 | 6 / 4 | 0 / 4 |
| Before on the eight held starts | 75 / 82 | 8 / 8 | 29 / 29 of 67 | 4 / 3 | 1 / 2 |
| After on those held starts | 39 / 47 | 8 / 8 | 26 / 25 of 67 | 7 / 1 | 0 / 0 |

Two shared course openings never supplied a legal far feed, releases `8753` and `10023`. The only failure after a legal feed was a later offer on `12799` in the before-held role. There were no lost opening requests and no legal feeds outside the logged request windows. The receipt names every no-feed or far failure, including the ones later in a point. The change in length in the held comparison is not an opening failure. Both held roles paid every opening they were actually offered.

No role had a cell both sampled from at least five starts and returned at least 90% of the time. Pooling role observations descriptively, a ball located below 1.00 m at its main witness paid 17/39, versus 184/197 at 1.00–1.25 m. The right of +.30 m paid 14/24, the left of −.30 m 35/40, and the center 152/172. The low and wing slices overlap and played balls across matched roles are not independent. The path-wide scan found a small number of high crossings before later witness or contact, one in each practice role and two in the before-held role. These are four role observations, not four different high starts. None was recorded after. Counting any witnessed crossing or physical contact, rather than one reference per ball, increases the four projected coverage totals to 36, 30, 39 and 30 of the same 67 sampled cells. Neither count implies reliable coverage of unoffered cells.

The longest actual point was `9831` in the frozen course, with **31 returns from 32 deliveries in 53.92 simulated seconds**. Its near-side bounces occupied 21 different 10 cm table squares, spanning .657 m laterally and .550 m in depth. Consecutive bounces were a median .361 m apart, and ball speed immediately before the near-side bounce ranged from 4.13 to 5.96 m/s. The carried arm on the same start made nine returns. The longest held start, `15161`, made 29/30 before and 10/11 after. The 30 before-held bounces span .591 m laterally and .454 m in depth across 18 squares. The two benchmark worlds share the recorded start and draw stream, not the later physical ball after the point diverges.

![Actual projected receiving locations and outcomes](actual-receiving-coverage.png)

[Combined spatial and native accounting](results.json) · [Frozen practice replay](frozen.json.gz) · [Carried practice replay](live.json.gz) · [Before assessment replay](before.json.gz) · [After assessment replay](after.json.gz)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
nice -n 12 python -m scripts.experimental.tt307_physical_report watch
python -m pytest -q tests/test_tt307_physical_report.py
```

The watcher uses one worker in sequence and only starts a role once its complete fixed tape is present. If needed, pass a single completed role (`frozen`, `live`, `before`, or `after`), then use `report` to combine the audits.
