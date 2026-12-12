# The fixed motor's median advantage did not repeat

The [TT754](../tt754_tolerance_course/README.md) fixed controller made 317 returns on TT615's 24 historical starts. The previous drive made 320. Both medians were 7. Immediate failures fell from six to two, still one too many for the requested opening standard. Both immediate failures of this controller had more than 8.5 ticks to the receive line at cue +10.

| Controller | Median compact | Median lateral | Total | Immediate failures |
|---|---:|---:|---:|---:|
| TT553 | 4.5 | 3 | 137 | 5 |
| TT708 | 24.5 | 2 | 320 | 6 |
| TT754 fixed | 12.5 | 4.5 | 317 | 2 |

TT478 answered all 317 returns. Lanes observed were 107 left, 132 middle and 102 right. There were 338 contacts in 341 opportunities, including 12 failures on the arm's own half. All 24 endings were real failures. The report checks initial receipt equality with TT710, replay of public-packet actions, sequence, native events, count and credits. The 51 corrections are the same 55 mm trigger throughout. No replayed donor points or fresh assignments. No online learning. Game simulation used 429.8 worker CPU seconds.

[Protocol](protocol.json) · [Report](summary.json) · [Code](../../scripts/experimental/tt756_motor_replication.py)

From repository root with the environment in the reconstruction handoff, run the following for this study. All TT756 and TT758–761 runners use the same four-shard command with the matching module name. Existing files are checked and skipped. For clean simulation use a separate copy retaining the signed protocol and omitting its run outputs.

```bash
m=scripts.experimental.tt756_motor_replication
for i in 0 1 2 3; do python -m "$m" "$i" & done
wait
python -m "$m" report
```
