# Learning when to trust the correction

After [TT1680](../tt1680_intent/README.md), a second pilot reused the 92 later historical cuts. The online player changed 17 decisions relative to freezing the benefit estimate. It earned one more return than frozen and one fewer than the incumbent.

| Player | Changed from incumbent | Legal | Saved | Retained of 46 |
|---|---:|---:|---:|---:|
| Incumbent | 0 | 46 | 0 | 46 |
| Fixed unit gain with learned gate | 13 | 44 | 0 | 44 |
| Learned gain with frozen gate | 13 | 44 | 0 | 44 |
| Online | 16 | 45 | 1 | 44 |
| Shuffled practice | 0 | 46 | 0 | 46 |

The teacher used all 82 mixed cuts to measure the same delayed correction at 17 amplitudes from zero to twice the predicted change. The learner estimates the average successful amplitude by pooling nearby observations. Kernel ridge estimates the two awards for the incumbent and for the average perturbed movement. Use the continuous correction only on a TT1546 alert and a positive predicted difference. Each chosen outcome adjusts its own estimate by 0.35 times the local award residual. Only chosen correction successes contribute their amplitude. Play uses no teacher trial or unchosen award. All 174 original awards, contacts and applicable exit velocities agreed.

## Three online award changes relative to frozen

* A fault on launch 13184 reduced the estimated value of continuing the ordinary stroke on 11320. It contributed +0.149 to a correction advantage of +0.123. The learner switched and saved 11320.
* A fault on 6055 contributed +0.147 to a correction advantage of +0.059 on 12324. This switch spoiled a win.
* On 6670 the estimated advantage fell from +0.044 to −0.267. Keeping the incumbent preserved a win.

These individual contributions hold other recorded residuals fixed. The kernel scores are unconstrained and can fall below zero. For example, the incumbent score fell to −0.031 on 11320. The 16 applied amplitudes only varied from 1.005 to 1.044. The practice average mostly reproduced unit gain. The shuffled control never replaced a stroke. The acceptance test failed. These are repeated developmental cuts with fixed subsequent approaches, so there is no evidence of improved live performance.

[Protocol](protocol.json) · [Results](summary.json) · [Runner](../../scripts/experimental/tt1681_gain.py) · [Tests](../../tests/test_tt1680_intent.py)

## Reproduction

From the repository root use the archived plans and observations. The run commands replace the two summaries, including CPU times. TT1681 pins the original TT1680 summary, so regenerate the TT1681 plan in an empty output directory after rerunning TT1680. For a full rebuild start in a copy without either TT1680 or TT1681 output directory.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
for m in scripts.experimental.tt1680_intent scripts.experimental.tt1681_gain
do
    .venv/bin/python -m "$m" design
    .venv/bin/python -m "$m" run 1
done
.venv/bin/python -m pytest -q tests/test_tt1680_intent.py
```
