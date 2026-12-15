# CL273 · Waiting for the ball to come back is too late for these low strokes

[Protocol](PROTOCOL.md) · [Timing audit](../../scripts/continual/low_notice.py) · [Paired trials](../../scripts/continual/notice_trials.py) · [Score](../../scripts/continual/notice_score.py) · [Timing data](notice.json) · [Coverage](results.json)

In [CL272](../cl272_prep_time/README.md), adding .2 seconds before the earned cue enabled stable solutions to five of the eleven low misses. Check how much time the public camera actually provides. Count 60 Hz controller packets, including tracker predictions between camera exposures. Wait for the previous legal receipt. Detect incoming motion when the estimated forward velocity falls below −.85 m/s. Stop on a gap or when the ball reaches the usual decision region.

| Start | All available / 85 | All median lead in ticks | Low available / 11 | Low median lead | Low contacts | Low legal |
|---|---:|---:|---:|---:|---:|---:|
| First packet | 85 | 10 | 11 | 4 | 2 | 0 |
| Third packet | 80 | 8 | 11 | 2 | 1 | 0 |
| Fifth packet | 73 | 7 | 9 | 1 | 0 | 0 |
| Usual cue | 85 | 0 | 11 | 0 | 0 | 0 |

No signal preceded physical opponent contact or triggered after the last shot. There were at least 12 ticks of warning on 33 of 85 arrivals and **zero of the eleven** low misses. The earliest signal gave them 2–10 ticks, about 33–167 ms. They are a selected subset of failures.

All original command prefixes up to the first packet were replayed against the reactive opponent. At that point simulate the same 57 privileged teacher proposals with the real time available. Retain the past commands until the chosen packet, with independent reconstruction of the original reference. Missing cues retain the original schedule. Nominal original approaches matched at the same absolute time. Median closest distance fell from 230 to 192 mm under the first signal. Even with foreknowledge of the target, no stroke returned the ball. Do not train a trigger for these movements from the first incoming packet alone.

Under CL161 settings run `python -m scripts.continual.low_notice`, then `python -m scripts.continual.notice_trials 0` and repeat with 1, then `python -m scripts.continual.notice_score`. The stored earlier states skip original prefix replays. The two completed workers took 78.75 CPU seconds for capture and 190 distinct nominal branches. The first interrupted attempt used a strict zero check for the unused gripper command. Its largest magnitude was below 7e−16. The completed check uses tolerance 1e−12. Setup and partial replay cost from that attempt is excluded.
