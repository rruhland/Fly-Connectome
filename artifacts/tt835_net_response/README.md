# Test a lift for the crossing with a limit on length

For each early TT834 carried alert with predicted radius under 70 mm, use a bounded linear response to raise the estimated crossing by 12 cm while nudging the landing toward midtable by up to 20 cm. The learner issues joint commands directly with body feedback. Test from the same signed prefix through award, reissuing every suffix and checking the incoming identity. Clean counts only legal shots that avoid a net separation. A legal shot touching the net still earns the normal return.

| Native historical practice | Legal | Net touches | Clean legal | Saved | Spoiled |
|---|---:|---:|---:|---:|---:|
| Old movement | 66/73 | 11 | 60 | 0 | 0 |
| Lift | 68/73 | 7 | 64 | 4 | 2 |
| Reverse | 49/73 | 25 | 40 | 1 | 18 |
| Old on physical subset | 23/28 | 8 | 20 | 0 | 0 |
| Lift on physical subset | 26/28 | 5 | 23 | 4 | 1 |

The intervention fell short of three net legal gains and exceeded the one-loss limit. The fixed physical subset caught every immediate gain. Carry bought just one additional clean return on balance. Stop the learned trigger. On TT811 the lift gained three with no loss, but TT783 and TT786 each lost one. This does not establish what happens on the next shot. The physical subset was inspected and is historical. A separate joint test in TT837 combines that subset with the long-shot correction from TT818.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt835_net_response.py). Run `python -m scripts.experimental.tt835_net_response 0` through worker 3 then `report`. 747 worker CPU seconds.
