# CL823 · The learner recovered a table response and carried the wrong lesson to the desk

[Protocol](PROTOCOL.md) · [Estimator and matched controls](../../scripts/continual/native_residual_priors.py) · [Raw scores](results.json) · [Checks](../../tests/test_native_residual_priors.py)

**Stop before changing actions.** Reusing table coefficients hurt early predictions in 21 of 24 simulated first drops and all eight recorded arm activations. Retaining the same desk history helped the next drop. Returning to the table worked better with its own prior alone than with additional desk memory, in all eight games. No shot was selected by this predictor.

## First five supported reads

Mean absolute displacement error in degrees across the three pitch axes. Reset removes the most recent task's coefficients. It keeps the original table prior on return. Fresh clears every candidate and refits from zero. The second drop includes the preceding desk movement and supervised recovery unless explicitly restarted.

| Predictor | First desk | Second desk | Return to table | Desk 65 R8 |
|---|---:|---:|---:|---:|
| Learn and reweight | .0593 | .0432 | .0902 | .1805 |
| Reset latest transfer | .0571 | .0430 | .0804 | .1659 |
| Fresh | .0571 | .0430 | .1334 | .1659 |
| Rotate newest axes | .0588 | .0430 | .0917 | .1799 |
| Frozen mean | .0546 | .0821 | .1731 | .1600 |
| Reweight without refitting | .0552 | .0863 | .1389 | .1613 |
| Equal weights while refitting | .0587 | .0430 | .1029 | .1804 |
| Constant velocity | .0530 | .0864 | .1812 | .1501 |
| CL739 response | .0466 | .0387 | .1327 | .1605 |

A restart at the second drop, still supplying the table prior, scored .0869°. The improvement to .0432° with continuing adaptation also occurred without the table prior. The .0804° result on return retained earlier table knowledge and improved on the fresh .1334°. Giving credit to the desk for recall would reverse the conclusion. The mean weight of the retained table response on return rose from 1/3 to .630 after five supported readings. Desk weight fell to .162.

The transfer expected too much immediate movement. The first supported read after a new command had zero displacement on every R8 trace. The transferred estimate missed by .064° there. On supported held axes the overall R8 errors were .110° updating, .103° extrapolating and .101° with the eight-tap command response. At 18 material reversals including repeated donor pairings the corresponding errors were .419°, .536° and .296°. The reversal subset uses two successive opposite movements of at least two counts each, labeled retrospectively. The 18 instances represent six actual events in eight previously examined activations. No contact or action attribution on hardware.

## What the learner can see

Use [CL819](../cl819_phase_transfer/README.md)'s 24 donor games, 24 mechanically continuous desk pairs with joint updates through the return, and eight distinct held games. Replay the same donors against the public R8 recordings independently, each activation paired with three different donors. Average by held game or activation. Table uses **every** native 60 Hz read, desk one exchange per observation at about 30 Hz. The earlier CL819 midpoint comparison scored only alternating reads. There is no fixed conversion of velocity between clocks. Table references are clipped after the public action. Desk angles are rounded to 4096 counts per turn. Initial rest is assumed and physical short histories never cross a reset.

Each task supplies a prior per pitch joint by fitting acceleration relative to constant movement. Update each candidate after each observed interval using a common ridge matrix. The error before the next reading updates relative likelihood across all three axes, with leverage from the common design. A new task also gets a fresh candidate. Confidence from a transferred matrix cannot explain the difference because candidates transfer only their means. No distinct apparatus or trial identifiers. Eligibility means a nonzero change among the last eight writes, including the current command. Train on all completed measurements. Earlier acquired controllers generated the motion. The tabulated statistics measure predictive value only.

About 1.42 Python CPU seconds. Use CL819 inputs and the pinned real-bouncing object.

```sh
python -m scripts.continual.native_residual_priors
python -m pytest -q tests/test_native_residual_priors.py
```
