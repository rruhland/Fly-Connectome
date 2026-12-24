# CL750 · Two long simulated runs and six starts with no active strike

[Protocol](PROTOCOL.md) · [Extensions and verifier](../../scripts/continual/complete_offer.py) · [Results](results.json)

The three trajectories still live at four seconds all went off the edge before twelve. **The best centered runs had 24 and 25 consecutive active hits.** Centering kept the same 2-hit median longest run as CL739 and the same six starts without an active strike out of 16. The four-hit criterion was unchanged. Two releases account for 30 of the 33 extra active contacts over the drift control. [CL751](../cl751_shaft_repeat/README.md) tests new starts.

| Release and arm | End of four seconds | Complete longest | Active interval | Median rise | Within 140–180 mm |
|---|---:|---:|---|---:|---:|
| 74906 drift, flexible | 10 | 17 | .52–6.29 s | 162 mm | 16/17 |
| 74906 center, flexible | 6 | 24 | 1.92–10.26 s | 162 mm | 24/24 |
| 74907 center, rigid | 11 | 25 | .54–8.34 s | 132 mm | 5/25 |

On 74906 the fifth contact interrupted an earlier three-hit run. Only contacts 6–29 count toward the 24. On 74907 contacts 2–26 qualified. Active requires local upward speed over 50 mm/s and rise ≥45 mm per contact. The two streaks came with swapped joint response. The flexible trial used ordinary rolled cameras with opposite recorded disturbance. The rigid trial used slower, dim rolled cameras without the recorded disturbance. All four slow flexible releases in this panel had zero active hits.

| Controller | Total active | Longest | ≥4 consecutive | ≥8 consecutive | Edge / settled | Near ready |
|---|---:|---:|---:|---:|---:|---:|
| Original | 30 | 5 | 4 | 0 | 5 / 11 | 6 |
| Drift | 48 | 17 | 4 | 1 | 5 / 11 | 7 |
| Center | 81 | 25 | 4 | 4 | 4 / 12 | 7 |

Neither long centered flight ended near ready. Their five-axis measured reversals were 165 and 153 over the extended runs. In 72 and 209 changed writes respectively at least one joint took the full eight-count step. Command motion and post-stop travel remain concerns. The four-second results for all already-terminated trials are unchanged. Summaries mix four and twelve second observation clocks and may understate residual motion on already-ended recordings. Distinguish this from a matched physical reset test.

An independent command-only replay by first_strike_uncertainty reproduced the simulated angle histories and contact fields on all three extensions. A separate policy check reissued 7,248 joint vectors across the 48 records using only public observations, movement permission and quantized encoders. No independent video or real-arm comparison. All policies use the same supplied assumptions as [CL749](../cl749_shaft_control/README.md). All 45 previously terminal trials remain in the comparison. No cherry-picking by length.

About 37.76 Python CPU seconds excluding Node. Generate only the three open continuations in archive order. The scorer checks prefix agreement and all subsequent receipts.

```sh
for k in 0 1 2
do
    python -m scripts.continual.complete_offer "$k"
done
python -m scripts.continual.complete_offer
python -m pytest -q tests/test_complete_offer.py
```
