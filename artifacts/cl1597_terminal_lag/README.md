# CL1597 · More accurate joints left the same number of legal returns

[Protocol](PROTOCOL.md) · [Movement](../../scripts/continual/terminal_lag.py) · [Native test](../../scripts/continual/terminal_lag_native.py) · [Scoring](../../scripts/continual/terminal_lag_score.py) · [Results](results.json) · [Evidence](trials.json.gz) · [Tests](../../tests/test_terminal_lag.py)

**Retain CL908.** Position compensation halved median joint error. It saved one nominal return and cost one. No movement rescued any of the original 26 complete misses at nominal height. Three of those touched the paddle under position compensation.

Following [CL1593](../cl1593_drive_swap/README.md), estimate the arm's response directly from the 133 of 141 original CL909 ordinary follow-ups with sufficient joint measurements. Use CL1505's per-joint linear regression of position and speed errors on approach and terminal rates, with ridge .002. At the cue, invert a two-by-two system per joint to match the original target displacement and terminal speed at the same time. Retain the bounded CL908 decoder. Correct one error, both, or rotate the two-error model by two joints as a control. All weights are fixed before testing. Only the existing public forecast and joint reference are needed to issue the movement.

## Native reissue on all 210 later approaches

Stable means legal at all three heights. Saved and lost count changes against the original on identical starting cases. Errors are medians of five-joint norm at the original meeting clock on the 205 common measurable prefixes, in radians and radians per second. Contact at that time may affect the measurement. Variation sums absolute successive differences in command and measured joint velocity on common nominal prefixes, averaged across cases. Turns count direction reversals when both adjacent increments exceed .001 rad in magnitude.

| Response | Contacts | Legal nominal / −1 / +1 mm | Saved / lost | Stable | Stable gains / losses | Position / speed error | Command / velocity variation | Turns |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original |184|168 / 176 / 171|—|154|—|.0452 / .431|2.79 / 24.10|5.05|
| Position |187|168 / 175 / 173|1 / 1|157|6 / 3|.0219 / .407|2.78 / 23.92|4.97|
| Speed |184|166 / 174 / 170|0 / 2|149|1 / 6|.0599 / .446|2.90 / 24.62|5.16|
| Both |186|167 / 175 / 173|1 / 2|157|6 / 3|.0284 / .408|2.89 / 24.30|5.01|
| Rotated |184|167 / 174 / 173|1 / 2|158|6 / 2|.0500 / .448|3.06 / 25.03|5.81|

Among the original and three genuine alternatives, 164 wins and 41 failures were unanimous, including 23 unanimous misses. CL914 had only one rescue in 101 approaches. Position and both saved 7377 stroke nine and displaced 10309 stroke five, as did the rotated control. The original already won both perturbations of 7377. The registered two-rescue threshold failed, so no paired advantage policy was trained. None of CL1102's 21 faults in 109 approaches were rescued. Position held 88 nominal and 79 stable there. Its entire net stability gain came from CL914, and rotating the fitted maps matched or exceeded that gain in both panels.

## Where to aim next

A [secondary check](GAP.md) used the [CL919 forecast gap](../../scripts/continual/terminal_gap.py) projected along the paddle face. [Measurements](gap.json) cover all 210 cases. The intended pose itself was already wide on every original miss.

| Original award | Count | Intended above 55 mm | Median gap at intended / measured / position-corrected pose, mm |
|---|---:|---:|---:|
| Legal |168|26|25 / 26 / 27|
| Contact fault |16|13|74 / 88 / 89|
| Miss |26|26|106 / 111 / 112|

Prioritize a different intercept target on wide forecasts. Preserve the 26 legal wide cases as displacement controls. This static approximation cannot establish physical reachability or actual ball position at contact.

The full inverse decision took median .74 ms, p99 5.36 and maximum 9.50, excluding the camera and actuation. All 3,150 native conditions passed independent tape reissue. Original nominal awards, contacts and issued commands before recovery matched the archive. This is a development comparison of individual opportunities. It establishes neither live-game benefit nor end-to-end timing.

## Reproduce

Use the environment from CL1593 and a disposable checkout without generated outputs. Native testing used 127.05 CPU seconds before final serialization, scoring .60 and the secondary measurement 7.56 including imports.

```sh
taskset -c 2 .venv/bin/python -m scripts.continual.terminal_lag_native
taskset -c 2 .venv/bin/python -m scripts.continual.terminal_lag_score
taskset -c 2 .venv/bin/python -m scripts.continual.terminal_gap
taskset -c 2 .venv/bin/python -m pytest -q tests/test_terminal_lag.py
```
