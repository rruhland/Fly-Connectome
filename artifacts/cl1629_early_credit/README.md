# CL1629 · The right pitch effort on seven familiar arms failed on two new delays

[Protocol](PROTOCOL.md) · [Practice](../../scripts/continual/early_credit.py) · [Play](../../scripts/continual/early_credit_play.py) · [Action exchange](../../scripts/continual/early_credit_swap.py) · [Tests](../../tests/test_early_credit.py) · [Fit](fit.json.gz) · [Results](results.json.gz) · [Exchange records](swap.json) · [Checksums](files.sha256)

**Reject promotion.** The joint and optical selector gained two powered hits and one pair on the two new actuator assignments. Both new pairs it acquired came from the same release and it displaced a pair elsewhere. The optical selector gained four hits and five pairs. Omitting setup 0 removed the net hit gains for both selectors.

## Learn from paired outcomes

[CL1622](../cl1622_pair_leverage/README.md) found 19 possible additional pairs on seven repeated actuator assignments, but its safe practice choices never applied at the observed lower rebound ratios. Here the first revision with ratio below .75 triggers a direct choice among the original command policy and 45 short changes to the pitch drive. Each requests a common step of −8, −4, 0, +4 or +8 counts for 1, 2 or 4 writes after 0, 2 or 4 intervals. The ordinary rate, acceleration, travel and expiry constraints remain in place. Every mode continues the underlying controller from its own commands and readings.

Use only 38 eligible histories among the 56 earlier practice offers, each under 16 arm responses. The remaining offers still update the observer. Alongside usual, exchanged and one-interval delay, practice included 13 randomized joint-specific delays with signed or absent recurring disturbance per group. For each of these 608 cases, compare all actions against the same uninterrupted base prefix. These are simulated branches of repeated launches. Only the unchanged branch teaches later practice movements.

The training label is the change in powered hits up to two, plus one for a pair, with another point subtracted per lost hit. Add .1 times the change in each of two clipped rise margins, normalized by 20 mm about 45 mm. Missing or expired impacts get the lowest margin. From the second impact onward count consecutive lift >50 mm/s with subsequent rise ≥45 mm and impact before expiry. Scores and counterfactual actions enter practice and independent grading only.

The frozen forest averages 64 randomized trees predicting all 46 advantages. It sees optical time remaining, rebound ratio, estimated incoming and rebound speed and latest lateral mark. The full version adds six values per pitch joint from the current command and encoder history, including the estimated early response. Highest predicted advantage wins, with original at zero. Every active screen offer received a nonzero selection. No threshold tuning, backpropagation or simulated planning occurs during the choice. Wrong associations shift the paired labels cyclically by one arm variant within each practice release. Vision-only removes the 18 joint inputs from the selector. All selectors still share the same underlying pitch controller with its own encoder feedback.

## New mixtures of response delay

Use the prior Desk response shape with additional delays of (.75, 1.5, 0) and (.5, 0, 1.5) exchanges in shoulder, elbow and wrist order, preserving held gains. Each has 24 archived offers under each of the two contact laws, including four silent offers. The final column repeats all seven CL1622 assignments. Cells give powered hits / releases reaching a pair. There were no triples.

| Selector and observer | First mixture | Second mixture | Both, 96 offers | Earlier seven, 336 offers |
|---|---:|---:|---:|---:|
| Capped base | 25 / 4 | 29 / 3 | 54 / 7 | 250 / 43 |
| Full | 25 / 4 | 31 / 4 | 56 / 8 | 252 / 45 |
| Optical selector | 26 / 6 | 32 / 6 | 58 / 12 | 250 / 45 |
| Wrong associations | 24 / 3 | 29 / 3 | 53 / 6 | 244 / 42 |
| Average practice effect | 25 / 4 | 30 / 4 | 55 / 8 | 250 / 43 |
| Base with reset | 18 / 5 | 16 / 3 | 34 / 8 | 217 / 48 |
| Full with reset | 20 / 6 | 18 / 5 | 38 / 11 | 220 / 55 |
| Base with frozen observer | 13 / 4 | 10 / 3 | 23 / 7 | 175 / 41 |
| Full with frozen observer | 13 / 4 | 8 / 2 | 21 / 6 | 162 / 43 |
| Base with recent movement | 25 / 4 | 29 / 3 | 54 / 7 | 249 / 43 |
| Full with recent movement | 25 / 4 | 32 / 5 | 57 / 9 | 250 / 45 |

Full gained two openings and two pairs, displaced one opening and one pair. First offers gave 10 powered hits vs seven for base. Later offers gave 46 vs 47. Both new pairs were 155501 on constant rebound. The lost opening and pair were 155512 and 155513 on the first mixture under the combined law. Leaving out setups 0–3 gave hit margins 0, +2, +2, +2 and pair margins −1, +2, +1, +1. Recent carries the previous completed movement alone and updates during the current one. It beat full by one pair. Reset gave more pairs than cumulative memory but 21 fewer powered openings with the full selector.

The optical selector gained one opening and five pairs while losing two openings and no pairs. It gained pairs on both mixtures at 155501 and 155502 and on the second at 155513. On the earlier seven assignments, full gained 11 hits and lost nine, including nine pairs gained and seven displaced. The optical selector gained seven hits and lost seven.

| New mixtures | First-offer hits | Changed command histories | Rapid measured turns | Peak 500 ms travel |
|---|---:|---:|---:|---:|
| Base | 7 | — | 35 | 3.320° |
| Full | 10 | 85 | 34 | 3.243° |
| Optical selector | 8 | 88 | 35 | 3.338° |
| Wrong associations | 7 | 84 | 34 | 3.428° |
| Average effect | 7 | 49 | 35 | 3.347° |

On the earlier seven, full increased rapid measured turns from 92 to 95 while maximum settling fell 3.385° to 3.322°. Every original pitch trajectory and all 46 action scores on the base histories matched CL1622. The small motion changes do not establish safe use.

## What depended on matching the movement?

On unchanged base histories, the menu could add eight pairs on the new arms. Full ranked a winning response above zero on six but selected it on only two. Vision gave a winning action positive value on all eight and selected one on five. Wrong association selected none. Following full's own earlier movements changed three subsequent choices and no scores relative to the isolated interventions. The optical selector kept its choices, but the changed underlying movement history cost a hit on 155512. Its direct intervention score was 59 vs 58 chronological.

In a descriptive check, exchange only the chosen action between arms with identical camera histories while preserving each recipient's entire base prefix. Swapping the two new arms changed 58 choices and gave 55 hits / eight pairs vs 56 / eight matched. Three single-hit outcomes changed, two favoring the matched choice. On the earlier seven, six nonidentity cyclic assignments gave 241–251 hits and 39–46 pairs vs 252 / 46 matched. These are immediate effects, with no exchanged history carried forward.

**155502 under the combined law** illustrates both the benefit and the limit. All arms saw the same .588 optical estimate. Full requested −4 twice on exchange and rotation and −8 four times on delayed and distal. It recovered all four missing pairs and retained the other three. With the first new delay it chose −4 twice, with the second −4 once. Both stayed singles. The optical selector requested −8 four times everywhere, losing the opportunity on exchange and rotate while pairing both new mixtures. Identifying a useful difference among known arms did not guarantee appropriate choices when different joints were delayed together.

## Reproduction

Only the actuator and current encoder feedback were reissued. Camera and nonpitch histories, permission and expiry stayed archived. This is simulated development evidence on repeated releases. There was no physical test, deployment or qualification. The inherited manifests include archived input hashes. Training reads outcome labels only on earlier practice branches. The new mixtures use the same optical histories as the earlier seven.

Run in a copy without generated outputs. Six tests check the stored files. Recorded CPU seconds were 8.70 for practice, 29.18 for play and 2.90 for the action exchange, 40.78 total.

```sh
python -m scripts.continual.early_credit
python -m scripts.continual.early_credit_play
python -m scripts.continual.early_credit_swap
python -m pytest -q tests/test_early_credit.py
```
