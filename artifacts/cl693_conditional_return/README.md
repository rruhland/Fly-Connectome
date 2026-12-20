# CL693 · Active return to table after one drop

[Protocol](PROTOCOL.md) · [Transfer](../../scripts/continual/conditional_return.py) · [Statistics](state.json.gz) · [Verification](../../scripts/continual/conditional_return_score.py) · [Evidence](results.json) · [Tests](../../tests/test_donor_precision.py)

Reissue eight CL641 games with 20 legal arm returns and use the same mean of all 28 movement updates as CL683. Reissue the first pooled release 0 from that study with four qualified flights and 21,600 overlapping joint labels. Continue online in eight CL651 development starts from separate launch IDs. Reconstruct all priors and verify all public commands and native witnesses. The drop and table share the arm statistics. They retain their own visual readers and goals, with alignment and encounter plane on the drop and forecast, readiness and directional assistance on table. The mean at the first switch differs from simply preserving the final accumulated table state.

**Mechanism.** The six-dimensional projection P used by the drop omits details of the requested reference and command. A [regression imputer](https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/impute/_iterative.py#L417-L464) estimates missing inputs from observed ones. We instead have all measurements and ask whether some of their relationships are specific to this skill. Estimate the full feature vector from its projection using the earlier table second moment G. The least squares lift is L = G Pᵀ (P G Pᵀ)⁻¹. Insert L P on both sides of the drop's additional second moment, transposing on the right, and on the left of the corresponding command cross moment. The minimum-norm control uses identity in place of G to estimate L. Both preserve the complete projected drop statistics to tolerance. Neither changes the earlier table data.

| Motor memory | Later complete streaks | Total | Median |
|---|---|---:|---:|
| Ignore drop | 1 1 0 2 1 1 3 2 | 11 | 1 |
| Carry all | 2 2 0 4 1 1 4 2 | 16 | 2 |
| Conditional | 3 1 0 1 1 3 3 6 | 18 | 2 |
| Minimum norm | 2 6 0 2 1 1 1 3 | 16 | 1.5 |

**Retention passed here.** All three update rules retained the previous median and all prior openings. Conditional lost the first half to each alternate update rule and lost its total advantage when its best gain was removed. Stop that completion rule. Carrying all observations improved four games and lost none vs ignoring the drop. This exploratory result warrants a test with another donor and an explicit memory-weight control. [CL647](../cl647_interleaved_play/README.md) previously saw damage from a different switch. These eight starts are reused across interventions, without a fresh median claim.

The opponent answered 60 of 61 legal returns. The conditional arm saw 12 multi-dimensional changes in 18 replies, seven repeatedly. All recorded choices used index zero. Its policy p99 was 2.35 ms with three calls above 16.67 ms. Full loop p99 reached 50.91 ms in concurrent simulation. The miss in minimum norm preserved the count.

Run `python -m scripts.continual.conditional_return -1`, then `python -m scripts.continual.native_batch conditional_return 0 1 2 3`, repeat the latter with 4–7, then `python -m scripts.continual.conditional_return_score`. Primary design, implementation and analysis. CPU 368.11 s.
