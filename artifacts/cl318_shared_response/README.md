# CL318 · Does the table servo model help at a new goal?

[Protocol](PROTOCOL.md) · [Scores and hashes](results.json). Run `python -m scripts.continual.shared_response_score` from the root with PYTHONPATH=.:src and single-thread BLAS. Logged histories only. The time fields vary.

Mean absolute encoder-derived paddle center normal speed error in m/s. Each copy starts with the same eight online CL312 games, sees one of four CL317 frozen wrist histories and returns to the same eight CL314 hold games on other inputs. These copies do not create more independent table games.

| Model | First 12 active drop transitions | Remaining drop | Table revisit |
|---|---:|---:|---:|
| Shared, updated | .0420 | .0417 | .0470 |
| Table weights fixed | .0421 | .0448 | .0557 |
| Cold on drop | .0190 | .0214 | .0513 |
| Per joint | .0422 | .0415 | .0470 |
| Previous velocity | .0354 | .0552 | .1146 |
| Follow reference | .0332 | .0341 | .2874 |
| Update on table only | .0421 | .0448 | .0469 |

Both gates failed. The table-trained model initially improved mean joint error from 1.81 to 1.50 mrad against cold while more than doubling the error along the paddle normal. Further updates improved late speed error by only 6.9% over frozen. Encoder histories are quantized. This proxy includes quantization error and ignores speed due to blade rotation away from the center. At least one reference clipped on 256/762 active practice transitions, 0/863 wrist transitions and 351/931 revisit transitions. The operating ranges differ. No causal explanation follows from the clipping counts.

Stop this regressor. Inspect contact consequences from actual public motion. Recorded worker CPU 4.32 s. The shared predict and update pair took 0.238 ms at p99 excluding feature construction and perception.
