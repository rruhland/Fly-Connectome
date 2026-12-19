# CL629 · Where did the gain from practicing parts of a swing go?

[Protocol](PROTOCOL.md) · [Native intervention and policy](../../scripts/continual/block_credit.py) · [Independent command reconstruction](../../scripts/continual/block_credit_score.py) · [Results](results.json) · [Tests](../../tests/test_block_credit.py)

The independent causal_train review proposed working backward from arrival, changing a short segment while holding the later feedback policy constant. The primary implementation starts with the stronger [CL486](../cl486_live_revision/README.md) assisted rolling policy. Its public forecast, selected direction and revision four ticks into flight stay fixed. The actor receives the joint readings and references each cycle. It sees no branch outcomes or other controllers' commands at test time.

Practice each of 93 [CL510](../cl510_rolling_cuts/README.md) decisions three ways. Toward uses as much of the CL544 archived inverse player's difference from rolling as the symmetric ±.8 rate limits allow. Away mirrors it. Keep that change only on a unique win after a center loss. The alternate came from a separate assisted trajectory. Only the four rates per axis under test enter the current movement. Resume the same learned later blocks on each branch's own encoders.

| Four ticks relative to public arrival | Center legal | Toward | Away | Unique toward saves | Unique away saves |
|---|---:|---:|---:|---:|---:|
| −4 through −1 | 69 | 61 | 65 | 1 | 1 |
| −8 through −5 | 71 | 62 | 69 | 4 | 2 |
| −12 through −9 | 75 | 66 | 67 | 4 | 1 |

The rise to 75 used the first two updates on the **same practice inputs**. The three stages supply 13 nonzero labels among 279. Each block reads the four nearest stored public forecasts, desired directions and encoder lags. Weight by inverse regularized squared distance with twice the weight for nonzero examples. Include losses and ties as zero corrections. The learned correction changed commands before arrival on 39/122 and 26/66 other decisions, including 10 and 12 original failures.

| Held decisions, legal / stable | Rolling | Learned | Negated | Mean | Shuffled |
|---|---:|---:|---:|---:|---:|
| CL488, 122 | 98 / 85 | 99 / 83 | 100 / 83 | 96 / 83 | 98 / 83 |
| CL523, 66 | 42 / 40 | 42 / 41 | 43 / 39 | 42 / 41 | 41 / 38 |

**Stop the credit rule.** Both rescues came on CL488. Neither also won at both ±1 mm initial height changes with the same cue. One previous win was lost. Opening totals stayed at 24 and 19 for every method. Negation had more nominal wins on both panels. These experiments establish that some short interventions can rescue the student's own misses. They do not establish transfer of the correct direction to new shots. Both [comparison panels](../cl586_paired_rosters/README.md) are development inputs. No complete rally or continuing update was evaluated.

Every branch was reissued by the second native evaluator, including the altered-height trials after nominal wins. Recomputed 79,089 individual nominal commands from public history, including the practice interventions with their fixed proposals. The two phases together used 3,179 branches and 240.22 measured CPU seconds. Run `python -m scripts.continual.block_credit -1`, then `python -m scripts.continual.native_batch block_credit 0 1 2 3`, then `python -m scripts.continual.block_credit_score` using CL510 settings. Primary implementation and verification.
