# CL1400 · The two triples survived tighter pitch limits

[Protocol](PROTOCOL.md) · [Starts](starts.json) · [Results](results.json)

Matched 745 contacts on 186 solver branches to within 3e-13. Keep CL1399 histories, lateral actions and expiry fixed. Reconstructed every pitch command. Vary only pitch after the new forecast. The extra distance is applied to the absolute reference. When already inside that margin allow holding or moving back. No existing physical limit is relaxed.

| Powered hits | New | Earlier drive | 2 counts reserved | 5 counts reserved |
|---|---:|---:|---:|---:|
| CL1389 histories | 32 | 29 | 31 | 29 |
| CL1391 histories | 23 | 23 | 23 | 23 |

Both triples survive either margin, although the larger one costs three pairs elsewhere. On 138808 the earlier motor also earns a pair on the new history. On 138821 the earlier motor loses a pair it had in its own history. Neither fresh loss recovers when reverting to the earlier drive at the forecast. Check earlier differences.

The outer limit changed 220/510 and 218/470 follow-through proposals and held all three pitch references stationary on 105 and 100 of those exchanges despite requested movement. The earlier motor required 91 and 78 changes. Peak change in delivered pitch increment reached eight counts despite a four-count bound on the desired change before limits. Reduce dependence on clipping before interpreting apparent settling as better control.

Run `python -m scripts.continual.pitch_space` then `python -m scripts.continual.pitch_space_score`. CPU 70.91 s.
