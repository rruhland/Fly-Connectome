# CL683 · Extra table experience helped on new drops, but selection by outcome was inconclusive

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/held_transfer.py) · [Verification](../../scripts/continual/held_transfer_score.py) · [Tests](../../tests/test_body_attention.py) · [Results](results.json)

Take the CL678 and CL680 table histories to four new releases with changed loads, damping, delay, gain, friction and drift. Earth gravity. The first and third use CL671's pair of registered cameras. The second and fourth use CL676's relocated cameras and empty-image memory. The first camera pair of observations is withheld on releases 0 and 3. No bounce training. All moving arms use the same table response, static alignment and assumed plane. No explicit outgoing target. Joint and visual predictors update during the drop except in frozen. Cold refers only to the joint inverse.

| Prior | 0 | 1 | 2 | 3 | Total |
|---|---:|---:|---:|---:|---:|
| Stationary | 2 | 3 | 3 | 2 | 10 |
| Practice | 4 | 11 | 3 | 7 | 25 |
| Practice frozen | 4 | 7 | 2 | 5 | 18 |
| Cold inverse | 5 | 5 | 4 | 5 | 19 |
| CL641 successes | 5 | 16+ | 7 | 8 | 36+ |
| CL641 all | 4 | 12 | 6 | 5 | 27 |
| CL641 random 20 | 5 | 16+ | 7 | 5 | 33+ |
| CL651 successes | 4 | 16+ | 6 | 7 | 33+ |
| CL651 all | 4 | 13 | 6 | 8 | 31 |
| CL651 random 14 | 4 | 15 | 5 | 8 | 32 |

Three recordings reached the six-second cap. The scoring rule compares the observed counts. Both success memories helped against stationary, frozen practice and cold inverse. Only the first beat updating practice on both detection schedules. Both beat updating practice in total and retained gains after deleting the best release. These particular release and camera combinations are confounded and there are only four new inputs.

The random groups retained 16 of 20 and eight of 14 successes, respectively. The first comparison with random changed the score only on the final release. The second gained one overall and lost on the schedule with missing detections. **Stop promotion of success selection.** This is evidence that table experience can affect subsequent task performance, with no reliable demonstration that outcomes identify the best memories to transfer. Retain the same-count and pooled controls.

For both success memories, measurable motion preceded first contact by 14.58, 33.33, 39.58 and 47.92 ms. The smallest margin is below one control cycle. No hardware claim. The stationary verification first used an older camera validator expecting a different packet delay. The final scorer applies the CL665 inspection to all roles. With the same local profile run `python -m scripts.continual.native_batch held_transfer 0 1 2 3` and `python -m scripts.continual.held_transfer_score`. Verified public reissue and native replay. Recorded CPU 485.67 s.
