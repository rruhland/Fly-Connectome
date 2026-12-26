# CL1292 · What the arm saw and learned

[Public sample report](desk65.png) · [Standalone HTML](desk65.html) · [Use local files](../../docs/reconstruction/BOUNCE_CHECKS.md#review-a-session) · [Protocol](PROTOCOL.md) · [Reader](../../scripts/continual/ready_report.py) · [Benchmark](../../scripts/continual/ready_report_score.py) · [Tests](../../tests/test_ready_report.py) · [Results](results.json)

![Eight chronological Desk 65 activations with camera and motion measurements](desk65.png)

The two artificial interruptions in [CL1288](../cl1288_track_loss/README.md) expose controller fragility. **The eight published hardware activations had no missing side ball in the first 150 ms of received frames.** Seven had at least one radius ≥1.45 times the held value, outside the older Reactive 8 rebound observer’s size range. In the first two recordings this occurred on the second and third reads after activation, reproducing the [original hardware finding](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/README.md). A visible mark can still be unusable. The current simulator player uses a different check.

| Matched report field | Desk 65 | CL1272 online |
|---|---:|---:|
| Early optical evidence | 8/8 activations | 31/32 releases |
| Enlarged side ball | 7/8 | 13/31 |
| Side ball absent at least once | 0/8 | 8/31 |
| Wrist ball absent at least once | 1/8 | 2/31 |
| Opening outside CL1268 comparison | 7/8 | 0/31 |
| Two visual lows | 8 | 27 |
| Median interval | 224 ms | 320 ms |
| Median horizontal drift | +2.41 radii | +.57 radii |
| Median rise | 2.19 radii | 5.66 radii |

For each of seven later real activations, updating the joint response across the entire stream predicted pitch increments more accurately than resetting at each drop. Equal-drop mean absolute error was .093° carried, .107° reset, .120° frozen. All models used the same broad starting weights. This comparison measures the predictor on recorded commands. It cannot show the motor would have improved.

The public report uses the saved radius ratios. For numeric Ready records use the first five consecutive visible pre-activation side ball and paddle observations for scale. This proxy can differ from the original tracker. Only the observed times enter the review. Missing frames and elapsed time between receipts differ. Median displacement, interval and rise condition on two visible local minima and use the camera reference. The two populations have different players, release distributions and selection. None of the results prove a physical cause. No estimate of the frequency of failed release detection is available in the real sample.

Run `python -m scripts.continual.ready_report_score` with the archived real-bouncing object available. Python CPU 1.29 seconds. The static PNG previews the HTML at 1200 CSS pixels.
