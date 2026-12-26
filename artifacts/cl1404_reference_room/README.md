# CL1404 · Transferring the reference changes the action

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/reference_room.py) · [Results](results.json)

[Ready records](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/practice.py#L154-L162) include home and joint limits. The [home](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/attempt.py#L29-L49) comes from held targets at creation. The [trial envelope](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/attempt.py#L572-L578) is ±8° around this reference, intersected with recorded device limits. A real log can expose this range without identifying a simulation's pre-alignment pose.

In the independent solver keep the initial physical arm fixed and move the secondary simulated pitch boundary. Keep ±34 counts relative to activation and at most eight per exchange. Center assumes this entire range is available. Constrained variants have only 20 counts of upward, downward or both directions at activation. All use the same new histories and expiry, no change to a real or native controller.

| CL1399 hits | Original stops | Center | Up restricted | Down restricted | Both restricted |
|---|---:|---:|---:|---:|---:|
| Repeat | 32 | 29 | 31 | 26 | 28 |
| Fresh | 23 | 23 | 22 | 26 | 25 |

Center changed movements on 28 and 26 of 31 activations. On repeat, four losses and one gain, one triple remaining. On fresh, one gain offset one loss. Earlier arm experience still helps repeat under all five conditions. On fresh with centered range the frozen table prior wins 28 to 23. A recording cannot show the outcomes of these changes on hardware.

Run `python -m scripts.continual.reference_room`. CPU 2.71 s.
