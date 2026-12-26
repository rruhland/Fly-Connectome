# CL1337 · Reassigning familiar responses during preparation

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/reuse_response.cjs) · [Sessions](../../scripts/continual/reuse_response.py) · [Verification](../../scripts/continual/reuse_response_score.py) · [Results](results.json) · [Tests](../../tests/test_reuse_response.py)

**Reusing earlier responses reduced the estimation error during the exchange and increased it after restoration.** All 22 powered second contacts of the first-response control survived. Two of its nine consecutive pairs disappeared on the first two restored drops in room one. In particular, at 133607 the learner still associated the fast response with the shoulder. At 133608 the association was back to the original one but the play history had already changed.

Retain the three eight-coefficient impulse responses learned at the first activated opening. During each subsequent preparation, compare the observed three-interval change with the forecast from each of the six assignments of those responses. Use CL1249's 20% uniform transition and likelihood update. The best assignment informs only the shared pitch readout on the next drop. No extra preparation, simulator labels or change to the physical order. The archive retains the vector actually used by the readout. The verifier reconstructs its assignment from observed commands and encoders and checks the actions.

| Same CL1336 development rooms | Initial response | Continuous fit | Reassignment |
|---|---:|---:|---:|
| Mean error before change | .126 | .077 | .126 |
| During change | .411 | .300 | .241 |
| After restoration | .124 | .148 | .210 |
| Powered seconds / 32 | 22 | 20 | 22 |
| Consecutive pairs / 32 | 9 | 8 | 7 |
| Total hits | 31 | 28 | 29 |
| Hits before change / 12 | 14 | 13 | 14 |
| Changed / 12 | 5 | 4 | 5 |
| Restored / 8 | 12 | 11 | 10 |

Mean error uses the [CL1336](../cl1336_changing_arm/README.md) three-interval unit response. First activated traces matched the initial response condition in every room. Three missed starts throughout, same inactive held controls, no sustained warnings, median one and best two. Reassignment yielded 22 edge exits. Compared with initial response over 23.50 matched seconds, rapid turns fell from 1.02 to .94/s and median jerk per speed from 509 to 492/s² at nearly identical speed. Against the continuous fit, two gained singles and one lost pair, all in one room. No promotion. Separate the effect of wrong initial response from lateral losses, insufficient height and the simultaneous remount before spending more on recognition.

Run `python -m scripts.continual.native_batch reuse_response 0 1 2 3`, then `python -m scripts.continual.reuse_response_score` with the audit absent to regenerate it. CPU 222.13 and 70.33 s excluding external processes.
