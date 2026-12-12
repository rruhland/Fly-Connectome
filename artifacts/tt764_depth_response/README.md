# A placement warning transfers, but the speed response is weak

Use the TT762 readout locked after 212 public examples from TT761 closing games. On TT756, take predicted landing depth below 50 cm, excluding wide and slow TT758 conditions. The cutoff was chosen after examining counts on TT763 legal returns. Test every flagged receipt including failures. Recompute each decision from the current sighting, body and issued TT754 drive. Use one preassigned response to the warning. Request 0.25 m/s more normal speed around expected impact with the bounded inverse. Reissue the opposite sign separately for diagnosis.

| Native result | Original | Boost | Reverse |
|---|---:|---:|---:|
| Legal | 18/21 | 18/21 | 18/21 |
| Legal landings within 38 cm of net | 13 | 9 | 14 |
| Median depth shift on shared wins | 0 | +4.3 cm | −2.6 cm |

Stop the response. Each sign gained a return and lost one. The boost reduced short landings by four but the median change on 17 common wins fell short of the 8 cm requirement. All 63 short tapes reproduced native events, duration and award on reissue. No game score or online adaptation claim. The 204.5 worker CPU seconds exclude initialization, fitting and restart overhead.

[Protocol](protocol.json) · [Report](summary.json) · [Code](../../scripts/experimental/tt764_depth_response.py) · [Resume command](../../scripts/experimental/tt764_resume.py)

The shared TT758 progress print expects a role name absent in this study's output. The first four workers exited at that print after saving each completed point. The wrapper handles that exact print error, checks the saved file and continues unchanged. Use it for clean reproduction too.

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt764_resume "$i" & done
wait
python -m scripts.experimental.tt764_depth_response report
```
