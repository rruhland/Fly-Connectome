# Desk 22 · When can the paddle respond?

**Ready now adapts the timing of later strokes.** On fresh draws this
improved two assisted rises with recovery on both the numeric and
rendered rigs. Three-hit results were mixed. A frozen inverse with
the same timing finished one repeat ahead on numeric inputs and three
behind on rendered inputs. All experiments were offline. No real
contact or real bounce sequence has been verified.

## The time available

Four older physical logs have 251 exchanges and 186 verified camera
marks. The last usable height estimate at activation was between
48 and 102 mm. These logs predate the current desk release system.

| Log in time order | Height mm | Host age ms | Two-mark projection ms | First pitch change ms | Active span ms |
|---|---:|---:|---:|---:|---:|
| 1 | 66 | 94 | −24 | unresolved | 135 |
| 2 | 48 | 67 | −8 | 933 | 1033 |
| 3 | 102 | 57 | 38 | 133 | 299 |
| 4 | 76 | 48 | 33 | 68 | 68 |

The [audit](../../../scripts/bouncing/window_audit.py) measures the
first active read with any pitch encoder more than 0.13° from its
activation value. This includes noise and either direction. The
usual UI response test requires larger, sustained, directional
motion. Negative projections extrapolate to the starting plane
before activation. These are estimated times with unknown shutter
and delivery delays. The logs do not identify the true contact
time or the cause of small joint motion.

The after-hold [diagnostic](../../../scripts/continual/bounce_fall.py)
uses only optical samples already available at activation. Pair
extrapolates from the two most recent consecutive marks with nominal
gravity. Fall compares time from the median earlier height to the
starting plane with time already spent falling to the last mark.
Both use a stationary blade. On the 126600 and 126700 rendered
20 FPS runs the pair estimate had 64.6 ms mean absolute error on
36 windows and fall had 68.0 ms on 38. On the 126400 and 126500
30 FPS runs errors were 33.6 ms on 67 and 42.6 ms on 73. There is
no correction for an assumed USB delay. The UI shows observed host
age and estimated height. Neither forecast controls a stroke.

## A virtual lift from rest

[Window](../../../scripts/continual/bounce_window.py) uses the
[Desk 21](../desk21/README.md) response bank. Predict the response to
a sustained 1.5° lift clipped to the local lower limit on each pitch
axis. This is a calculation only. No such test target goes to the
arm. Evaluate the 60 candidate responses every 33 ms to 200 ms.
Multiply each joint rate by the local vertical tangent and combine
using current response probabilities. The predicted peak time is
the weighted average of sample times with weights equal to positive
excess over 80% of the maximum speed. Below 10 mm/s retain the
original four-tick follow-up lead.

The deployed lead is capped at eight 60 Hz table ticks. It replaces
the extra four ticks only after the existing optical rise detector
fires. The normal desk arrival correction still applies. The
predictor updates from each encoder read and advances its history
with the rounded acknowledged target. The steady virtual lift
response is precomputed once per attempt. In 992 local calls to
observe, estimate lead and acknowledge, median time was 0.17 ms
and p99 was 0.27 ms, excluding transport and vision.

Carry the bounded response preferences across attempts in a single
Ready session. Reset them at a new Ready pose. Save the entering
penalties under `response_window` for replay. The table inverse
continues to persist independently. No new camera or motor setup,
output settings, gripper control or arming behavior. Historical logs
without the timing field retain their original behavior.

## Is the predicted response useful?

The evaluator replays the hypothetical step on the actual synthetic
drive from rest. The only common geometric factor is the local
tangent. Score velocity across the six times before feedback on this
attempt. This isolates drive response. It omits the true grip and
the effect of changing the contact point. The rotated prior moves
preferences one pitch axis while keeping the actual tangent.

| Mean absolute speed error, mm/s | Fixed bank | Retained | Rotated |
|---|---:|---:|---:|
| Numeric, 192 | 54.53 | 36.02 | 39.01 |
| First after switch, 22 | 57.89 | 64.13 | 62.59 |
| Second after switch, 22 | 55.55 | 32.33 | 34.23 |
| Rendered, 144 | 55.56 | 38.21 | 40.69 |
| First after switch, 20 | 53.18 | 61.98 | 58.03 |
| Second after switch, 20 | 53.14 | 32.96 | 36.63 |

The first attempt under a new drive favors fixed weights. By the
second attempt the ordering reverses. On the earlier 54 rendered
20 FPS draws, 42 releases were detected with median 61.5 ms until
first impact. Both the held virtual step and original policy exceeded
10 mm/s on 25 first hits and neither did on 17. In 90 draws at
30 FPS, 71 releases had a median 87 ms available. Both cleared that
speed on 50, only the virtual step on five, only the policy on three
and neither on 13. This compares speed at the original hit time.
The step is a sensitivity test, not an upper bound on all actions.

## Timing comparisons

[The simulator](../../../scripts/bouncing/window_score.py) retains
the camera clocks, drive families, independent memory per role,
direct command rounding, limits and return test from [Desk 20](../desk20/README.md).
There are no gradients or contact events in the controller.
A repeat requires two active hits with upward speed over 10 mm/s
and rises of at least 45 mm, then a settled return within 1.5° of
the starting targets. Triple counts three assisted hits regardless
of recovery.

In development, subtracting three ticks from predicted peak time
and using full peak time each scored 70 vs 64 old on 144 numeric
attempts. A fixed two ticks scored 61, six ticks 64, and reversing
the timing relation scored 61. On 168 new reversed-order attempts
the reduced lead got 63, full peak 70, and old 64. On 144 rendered
development attempts the scores were 37, 47 and 43. We selected
full peak and held it fixed for the following comparison.

| Fresh comparisons | Numeric repeats / 192 | Numeric triples | Rendered repeats / 144 | Rendered triples |
|---|---:|---:|---:|---:|
| Prior Ready | 69 | 6 | 45 | 2 |
| New Ready | 78 | 3 | 50 | 3 |
| Fixed response weights | 73 | 6 | 46 | 4 |
| Current attempt weights only | 77 | 5 | 48 | 2 |
| Rotated response prior | 76 | 3 | 49 | 4 |
| Frozen CL694 with new timing | 79 | 7 | 47 | 4 |
| Fresh motor and response per drop | 78 | 8 | — | — |
| Rotated motor labels | 76 | 5 | — | — |
| Cold | 0 | 0 | — | — |
| Reset | 5 | 0 | — | — |
| Passive | 0 | 0 | — | — |

* Numeric synthetic camera clocks gave 13 gains and four displaced
  wins. The net gain stayed seven without the best drive. Regular
  and transfer counts went from 34 and 35 to 38 and 40. In the first
  two draws after switches the count went from 14 to 18. On the
  first draw of every group it went from seven to ten. Returns tied
  at 180. All 185 triggers and 116 upward first hits were preserved
  in aggregate.
* Rendered table images with real room background and recorded camera
  clocks gave eight gains and three losses. Removing the best group
  left a net gain of two. Counts were 10 vs eight at 20 FPS and 40 vs
  37 at 30 FPS. In the latter group, regular rose from 14 to 19 and
  transfer fell from 23 to 21. Repeats on the first two after switches
  rose from nine to ten, while the first draw per group fell from seven
  to six. Returns tied at 111 and upward first hits at 75.
* On numeric draws, 11 gains and three losses first diverged at or
  after the first contact. Two gains and one loss differed earlier.
  On rendered draws those counts were five and two later, three and
  one earlier. A changed follow-up can alter the stored inverse and
  later attempts' first strokes. The rule does not rely on an observed
  rise being a verified impact.

The results favor timing for the current repeat objective. They leave
the value of joint-specific carry for longer sequences unresolved.
Re-running the integrated implementation on both synthetic panels
matched all earlier role traces, targets and results, excluding the
new diagnostic field. The earlier four hardware logs also replayed.
This evidence does not establish that the same timing works on a
physical drive.

## Reproduce

Use the project environment with single-thread BLAS. Run each row
again with 100 added to the first seed and `--transfer`. Counts are
per drive. Rendered runs add `--background` with the tenth sorted
held frame in `runs/visibility/held`. Camera clocks and backgrounds
stay local. The synthetic option is independent of saved camera files.

| Study | First | Count | Options |
|---|---:|---:|---|
| pilot | 125000 | 6 | |
| check | 125200 | 7 | --reverse |
| render | 125400 | 6 | --fps 20 |
| render | 125600 | 6 | --fps 30 |
| peak | 126000 | 8 | --synthetic |
| light | 126200 | 6 | --fps 20 --reverse |
| light | 126400 | 6 | --fps 30 --reverse |
| pair | 126600 | 6 | --fps 20 |

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m pytest -q tests/test_bounce_window.py tests/test_bounce_desk.py
python -m scripts.bouncing.window_score peak --first 126000 --count 8 --synthetic --out runs/desk/window126000.json
python -m scripts.bouncing.window_score peak --first 126100 --count 8 --synthetic --transfer --out runs/desk/window126100.json
python -m scripts.bouncing.window_audit runs/desk/window126000.json runs/desk/window126100.json
python -m scripts.bouncing.label_audit --paired relative prior runs/desk/window126000.json runs/desk/window126100.json
python -m scripts.bouncing.window_audit runs/ready/drops
```

In peak and light, `relative` is the deployed lead. In pilot, check
and render, `direct` is the deployed lead and `relative` uses peak
minus three ticks. All paired references use the previous Ready timing.
