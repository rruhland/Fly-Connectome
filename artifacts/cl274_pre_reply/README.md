# CL274 · One common setup motion before the opponent hits

[Protocol](PROTOCOL.md) · [Capture](../../scripts/continual/pre_reply_capture.py) · [Trials](../../scripts/continual/pre_reply.py) · [Results](results.json)

Replay CL242 once per point containing an earned reply. Save the actual arm at the fifth outgoing packet and at the first control after receiving credit for the previous legal shot. Both precede opponent contact on every input. With the ball out of play during the separated interval, reissuing the original actions reproduced joint and paddle positions and velocities and joint references within 6.2e−13 across all 170 checks. The response of the opponent and ball stays fixed. No extra control time.

For the eleven low misses used in CL272, measure whether each launch has at least one solution among its practice options (57 total). At the normal decision the practice teacher still knows the future flight. Stability requires the same movement at both ±1 mm checks.

| Start and movement | Valid / 57 | Median closest gap, mm | Touch / 11 | Legal / 11 | Stable / 11 |
|---|---:|---:|---:|---:|---:|
| Original | 57 | 230 | 0 | 0 | 0 |
| Receipt, individual | 57 | 85 | 10 | 4 | 4 |
| Fifth outgoing packet, individual | 51 | 42 | 11 | 11 | 11 |
| Receipt, all five positive | 57 | 104 | 5 | 4 | 4 |
| Receipt, pan and roll reversed | 57 | 182 | 2 | 0 | 0 |

The positive motion reproduced all four stable rescues of the individual setup at receipt. All passed clearance. Earlier individual preparation opened up seven more, with five preparations rejected for clearance and one for the combined configuration. An earlier trigger could also change the prior stroke. These are feasibility results from a selected failure set. Neither the public decision to begin moving nor the later stroke has been validated.

Run `python -m scripts.continual.pre_reply_capture`, then `python -m scripts.continual.pre_reply 0` and repeat with 1, then `python -m scripts.continual.pre_reply_score` under CL161 settings. Capture and trials used 231.03 CPU seconds.
