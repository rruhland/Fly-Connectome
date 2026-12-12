# Where TT919 actually received the ball

[Protocol](protocol.json) · [Flight records](summary.json) · [Code](../../scripts/experimental/tt921_mixed_receipts.py)

Reissued all combined games through native physics and measured paddle clearance at 55,056 samples. Minimum signed distance 15.25 mm. All 55 legal arm returns earned powered replies. All twelve opening shots were returned. The following table excludes those openings. A fallback is the ordinary stroke substituted for a broader request.

| Requested | Replies | Fallbacks | Legal next returns | No arm contact |
|---|---:|---:|---:|---:|
| High | 11 | 6 | 6 | 2 |
| Ordinary | 8 | 0 | 8 | 0 |
| Left | 11 | 1 | 10 | 0 |
| Forward low | 13 | 7 | 10 | 2 |
| Right | 12 | 4 | 9 | 0 |

Independent incoming paths crossed 12 distinct depth-resolved patches. Four crossed supported high patches at 1.25 m or above. All four ended in faults, including two without contact. All four were visible to the high cue at +10. The high movement activated three times. A left choice at onset kept control on the fourth. No forward-low request crossed a mapped patch before touch or termination. Six used the requested movement, three with a subsequent legal return. The finite patch sample alone cannot establish reachability.

Run `python -m scripts.experimental.tt921_mixed_receipts run`. Replays cost 112 CPU seconds. Existing records are checked against protocol, source and streak accounting.
