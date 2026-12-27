# CL1781 · A specialist improves weak pairs at high cost

**Reject both changes.** The weak specialist earned four more pairs on 56 weak films. It displaced two openings, doubled measured rapid turns there and lost 31 powers on the 56 livelier films.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/rise_reserve.py) · [Results](results.json.gz) · [Tests](../../tests/test_rise_reserve.py) · [Hashes](files.sha256) · [Score](../../scripts/continual/rise_reserve_score.py) · [Specialist](weak.json) · [Broad](both.json)

Fit shared pitch-rate coefficients over six windows relative to the first optical forecast. Include prepared position, the average three-read Ready response, ongoing per-joint response estimates and previous increments. The underlying [player](../cl1750_table_observer/README.md) keeps responding to the camera. Use 28 rounds of paired perturbations on the earlier 72 histories, either the lower rebound half or both. Practice contained **no** successful weak reference pairs. Neither fit learned a weak pair in that practice set. A score using minimum heights through both lifts still supplied feedback.

On the 112 already examined development films, score consecutive pre-expiry 45 mm rises from impact two and separately require paddle speed >50 mm/s for powers. Floor sums the least powers per offer over 13 shifts. Recompute the arm and its observer under the original optical history. The neutral key only removes the Ready speed input to the new correction.

| Motor | Powers weak / lively | All 45 / 50 mm rises | Powers / floor | Reach one / two / three powers | Lost openings | Rapid measured / issued |
|---|---|---|---|---|---:|---|
| Original | 61 / 78 | 170 / 158 | 139 / 122 | 93 / 38 / 8 | 0 | 79 / 76 |
| Weak practice | 64 / 47 | 160 / 148 | 111 / 104 | 83 / 26 / 2 | 11 | 159 / 164 |
| Both | 62 / 69 | 172 / 160 | 131 / 121 | 91 / 34 / 6 | 3 | 85 / 76 |
| Weak neutral key | 61 / 43 | 156 / 147 | 104 / 99 | 82 / 22 / 0 | 11 | 117 / 120 |
| Both neutral key | 62 / 76 | 173 / 160 | 138 / 121 | 93 / 38 / 7 | 1 | 84 / 72 |
| Original frozen after Ready | 61 / 77 | 169 / 155 | 138 / 116 | 93 / 38 / 7 | 1 | 82 / 72 |
| Weak frozen | 64 / 42 | 156 / 143 | 106 / 98 | 81 / 24 / 1 | 13 | 146 / 148 |
| Both frozen | 60 / 74 | 168 / 157 | 134 / 114 | 93 / 34 / 7 | 2 | 80 / 74 |

The weak fit reached 14 weak powered pairs vs 10 ordinary, 11 without the speed key and 14 freezing the observer after preparation. All occurred on arms with a normalized three-read response above +.2. Try a shorter correction on those arms with direct costs on both kinds of rapid turns. The median stayed one across all variations. No four-lift run. Used 94.69 CPU seconds.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
.venv/bin/python -m scripts.continual.rise_reserve weak
.venv/bin/python -m scripts.continual.rise_reserve both
.venv/bin/python -m scripts.continual.rise_reserve_score
.venv/bin/python -m pytest -q tests/test_rise_reserve.py
```
