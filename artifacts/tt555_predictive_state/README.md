# TT555 · Does longer direct sensorimotor history improve the predictive state?

**No gain.** The equally compressed current-packet, causal encoder-rate, reference-lag and previous-issued-command representation predicted both observed optical changes and achieved arm changes slightly better than the seven-clock history. No native game was commissioned under the prespecified TT555 representation gate. This does not answer whether more genuine online reward updates using the better measured current features can improve play.

The inputs are genuinely executed ordinary direct actions and public observations, not teacher controls or a nominal simulator. The 88 archived stock streaks collectively retain 47,107 full stereo/encoder/issued-command records on 473 real receipts and 385 legal returns (98 distinct played point IDs before the observation cut). The fitting cut admits 3,806 current early-inbound rows from all 473 actual receipts and 88 distinct source groups. There are 3,093 rows of ultimately paid receipts and 713 from faults. Grouping keeps continuation releases together. A masked stereo head has 3,742 observed three-clock and 2,921 seven-clock future optical labels, rather than assigning zero to missing looks.

Both state maps are fixed rank-12 reduced-rank regressions with identical ridge and label definition. The target is the actual observed visual or encoder innovation at +3 and +7 controls, relative to a causal motion extrapolation. It is not what a teacher intends, nor a synthetic flight. The future labels are available only during fitting. The baseline includes the same present stereo packet, backward encoder rate, actual reference lag and previous issued rate. The longer model receives the extra recent observation history and visibility markers. Whole held release groups were excluded from each fit and weighted equally.

| Whole-release-held normalized innovation RMS | Current with causal rates | Seven-clock history |
| --- | ---: | ---: |
| All optical | .704 | .706 |
| All achieved body | .393 | .394 |
| Fault receipts, optical | .685 | .688 |
| Fault receipts, achieved body | .407 | .413 |

The planned requirement was a material gain on both modalities without worsening the failed-receipt stratum. No modality improved. These are outcomes under an actual fixed direct policy, not identified response derivatives under a different command. They do not establish that public history is useless or that the simpler state can learn a useful correction. The genuinely online training protocol is a distinct question.

[Fit protocol](fit-protocol.json) · [Release-held outcomes](prediction-tests.json) · [Exact fitted observation map, not admitted](predictive-state.npz)

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1
python -m scripts.experimental.tt555_predictive_state fit
python -m pytest -q tests/test_tt555_predictive_state.py
```
