# CL1864 · How much of the lesson survives a short camera record?

**Losing the end of the record cost more feedback than isolating the gaps within it.** Under the eight observed recording lengths, the mean number of correctly ordered changes fell from 18 to 6.5 of 19. With missing marks as well it fell to 6.1. Allowing up to 500 ms of additional *already simulated* images restored it to 14.8. These comparisons change only the learner's retrospective evidence. No commands, motor permissions or deadlines change.

![Coverage by observed record length](coverage.png)

## What the comparison means for the real setup

Use [Desk 65 optical receipts 51–58](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/optical.csv) from the user's earlier experiments. The last visible record time ranged from 567 to 966 ms after activation. Reapply each coverage pattern to the same 141 [CL1862](../cl1862_arc_balance/README.md) simulated trajectories. These are repeated stresses on one development set. We cannot reconstruct the absolute ball and blade trajectories of the real releases from relative measurements alone. The real controller also started with a different movement.

Match each simulated exposure after activation to the nearest recorded optical read. When several marks share the read use the closest frame age. Preserve simulation capture and delivery times. Apply ball and face availability from the corresponding row, separately testing an end at the final optical read. The gap stress cannot reproduce whole camera outages between delivered rows, different detector errors or the loss of a held calibration. Extra coverage can use only images in the original simulation record, with no new mask beyond the cutoff. Keep joint observations and the earlier optical calibration unchanged. Count paired physical outcomes only in the [evaluator](../../scripts/continual/arc_visibility_score.py).

| Desk record | Last read ms | Full error | Gaps | Duration | Both | Both + 500 ms |
|---|---|---|---|---|---|---|
| 51 | 934 | 11 | 11 | 40 | 40 | 14 |
| 52 | 766 | 11 | 11 | 84 | 84 | 20 |
| 53 | 966 | 11 | 11 | 40 | 40 | 14 |
| 54 | 866 | 11 | 11 | 49 | 49 | 14 |
| 55 | 567 | 11 | 11 | 93 | 93 | 33 |
| 56 | 966 | 11 | 11 | 40 | 40 | 14 |
| 57 | 767 | 11 | 26 | 84 | 94 | 35 |
| 58 | 732 | 11 | 11 | 88 | 88 | 21 |

Each entry sums absolute count error against 221 powered lifts. Across the eight repeated masks, missing first awards were similar at 32 full and 31 combined. Missing second awards rose from 16 to 230, third from 8 to 184. Additional passive camera coverage reduced those latter two totals to 29 and 33. A short record can look like a one-lift failure even when the arm sustained more lifts. Keep such outcomes open-ended when learning. Preserving additional camera records for later review deserves a test with independent recording. These measurements cannot show whether extra footage would be usable under real dropout or why the original optics stopped.

[Chart script](../../scripts/continual/arc_visibility_plot.py). CPU 6.56 s with final chart. The pinned public real-bouncing commit must be available locally.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/arc_visibility.py) · [Tests](../../tests/test_arc_visibility.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.arc_visibility_score
.venv/bin/python -m scripts.continual.arc_visibility_plot
.venv/bin/python -m pytest -q tests/test_arc_visibility.py
```
