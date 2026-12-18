# CL577 · Fit joint commands directly against legal margins

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/margin_readout.py) · [Verifier](../../scripts/continual/margin_readout_score.py) · [Evidence](results.json) · [Tests](../../tests/test_effect_resolution.py)

Independent review by table_rethink proposed a shared inequality fit using the magnitude of errors on losing movements. Primary implemented a reduced experiment using existing [CL468](../cl468_late_axis/README.md) B perturbations. For each test launch, omit its entire history from the teacher observations and imitation fit. Train directly on approximate net clearance, signed distance to four table edges and face margin. Regularized least squares estimates a local response to ten changes in two time windows. Fit one public linear map jointly with squared positive-part loss. Double the weight on protecting legal movements. The policy reads public camera and body features, with command revision 14 ticks before rounded arrival and coefficient norm capped at one.

Training used 80 of 84 opportunities with a nominal hit and at least four readable responses before fold exclusions. It omitted misses, modeled drag without spin and used only nominal margins. The imitation control used CL470 teaching and kernel regression, with the same motion norm cap. Differences include feature nonlinearity and which samples could teach. This does not isolate the loss function.

| Native matched actions | Contact | Legal | Legal at all three heights |
|---|---:|---:|---:|
| Rolling | 88 | 69 | 64 |
| Joint margin fit | 90 | 72 | 61 |
| Constant fit | 90 | 69 | 64 |
| Imitation | 89 | 73 | 65 |

The margin model saved four and lost one. Robustness fell by two and one in the two halves. Stop. Imitation unexpectedly saved four without losing any nominal wins. Check it in CL579. Changed-height tests reuse the same movement. No live median. Reported CPU time covers the native engine, excluding readout setup and independent reissue.

Use CL524 settings and run `python -m scripts.continual.native_batch margin_readout 0 1 2 3` then `python -m scripts.continual.margin_readout_score`. Reported CPU seconds were 68.45.
