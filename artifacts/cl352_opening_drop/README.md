# CL352 · Better information alone did little for altered openings

[Protocol](PROTOCOL.md) · [Teacher and paired branches](../../scripts/continual/opening_drop.py) · [Audit](../../scripts/continual/opening_drop_score.py) · [Results](results.json)

Replay the 12 altered first playable offers from CL351. Keep the opponent, cue, prior joints and initial observation fixed. The ordinary control uses the same commands as the frozen altered condition. One teacher computes a surface update from the actual later camera observation on the same shot. The other substitutes that full measured crossing directly and retains the velocity adjustment. Both use information from the future and remain diagnostic only.

| Branch | Contact | Legal | Fixture | Short | Floor | Out |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary frozen | 12 | 10 | 0 | 2 | 0 | 0 |
| Altered frozen | 2 | 0 | 7 | 0 | 3 | 2 |
| Altered latest | 5 | 0 | 4 | 3 | 4 | 1 |
| Future optical update | 6 | 1 | 4 | 3 | 3 | 1 |
| Future optical crossing | 7 | 2 | 3 | 2 | 5 | 0 |

These opening draws were playable under ordinary response. The two future-camera branches together recovered just two altered offers, both at damping 53. Even the direct optical crossing lost five contacts. A correct measured crossing does not guarantee accurate extrapolation to the paddle. This result implicates the downstream representation or movement, without establishing impossibility. Stop adjusting the recognition speed on this family until the arm can convert altered openings.

The archived prefixes matched at the initial cue and both factual policies reproduced contact and legal status. Conditional trials used the per-tick motion reference through the strike followed by hold, without the next-shot recovery. Score each at its first legal return or fault. Use `python -m scripts.continual.native_batch opening_drop 0 1 2 3` then `python -m scripts.continual.opening_drop_score`. 60 branches, 106.64 CPU seconds.
