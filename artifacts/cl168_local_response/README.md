# CL168 · An impact model trained on 78 openings

[Protocol](PROTOCOL.md) · [Model](../../scripts/continual/local_response.py) · [Evaluation](../../scripts/continual/local_response_score.py) · [Results](results.json)

**Keep tool alignment, hold back the response model.** Practice lowered median error by 15%, 28% and 9% against the strongest simple baseline on each archive. The third result missed the 10% criterion. The later adaptive estimates improved overall, but updates on both CL152 panels damaged retention beyond the allowed 5%.

| Visible contacts | n | Physics | Fitted gain | World fit | Face fit | Face + updates | Cold online |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL144 earned | 46 | .283 | .312 | .314 | .240 | | |
| CL152 | 58 | .311 | .300 | .230 | .215 | .202 | .238 |
| CL163 | 73 | .289 | .237 | .240 | .216 | .207 | .207 |

Values are median velocity-vector errors in m/s against corrected camera readings. CL144 earned strokes come from the same games as opening practice, with distinct inputs. The others have separate launches. The observations describe the executed stroke at estimated contact, so a direct motor cannot use them to select that stroke. CL166 omits unreadable contacts and all misses here. Only six readable CL163 strokes used the actual wide pan drive. Their median / mean errors with practice were .321 / .797, with one error over 1 m/s. Do not treat the pooled CL163 result as validation on that movement.

The model starts with the normal impulse, then fits residuals in a moving face frame by recursive ridge regression. The inverse covariance starts at half identity. Residual targets and predictions are bounded to ±1 m/s per coordinate. The numerical comparison fits one multiplier by least squares. Scoring all readouts took .18 CPU seconds excluding loading and verification.

## Learning and displacement

Mean first-five error fell from cold .251, .256, .262, .350 to practiced online .162, .220, .233, .329 across the four separate panels. With continued updates the original .240 earned median rose to .261 and .256 after CL152 and .242 and .240 after CL163. Win-only updates yielded .201 and .203 on later inputs, slightly better than using every update. In isolated before/after tests a fault write helped on four of five next distinct launches in CL152 but only four of eight in CL163. Directly applying the last residual had .507 and .399 mean error, worse than freezing (.321 and .295).

A separate alignment test used the last readable impulse direction without any indication of grip switches. On CL087 and CL088, the frozen model assuming no rotation gave 1.021 and 1.031 median errors. Aligning with the last observation lowered these to .238 and .229 versus .351 and .350 for alignment plus simple physics. These small series have four consecutive starts per tool. The first shot after a change still inherits a stale correction. Alignment rotates the pose estimate, retaining CL166's nominal surface velocity approximation.

Run python -m scripts.continual.local_response_score with PYTHONPATH=.:src in the project environment. The score file includes separate outcomes, panel probes, retention and large errors.
