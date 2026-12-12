# Can public observations predict variations in sideways control?

**Stop this response fit.** Timing explained only 3.2% of variation on the four strongest intervention dimensions, far below the 25% threshold. Including public optical and body readings increased error. Even with the teacher movement available, the improvement was only 3.2%.

| Input | Reduction in squared prediction error on four dimensions | On all ten |
|---|---:|---:|
| Time remaining | 3.2% | 2.7% |
| Timing, camera and arm | −2.8% | −2.4% |
| Add supplied teacher drive relative to initial arm feedback | 3.2% | 1.6% |

Using the TT676 training archive only, measure the slope of modeled lateral displacement between opposing changes to each of five joint drives over two intervals. Include only pairs in which both movements were legal. Each dimension had 173–177 such pairs. The four dimensions with the largest mean effects were base and wrist rotation at both intervals. Fit one ridge model per dimension and exclude each game in turn, with both incoming angles of every movement assigned together. Error reductions are relative to the training-fold mean effect for that dimension. No new rehearsals. The four release groups and the restriction to legal pairs limit inference.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt677_response_transfer.py)

```bash
python -m scripts.experimental.tt677_response_transfer report
```
