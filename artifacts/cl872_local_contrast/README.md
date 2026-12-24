# CL872 · More visible releases and six new false starts

[Protocol](PROTOCOL.md) · [Observer](../../scripts/continual/local_contrast.py) · [Simulation](../../scripts/continual/local_contrast_panel.py) · [Checks](../../scripts/continual/local_contrast_score.py) · [Results](results.json) · [Tests](../../tests/test_local_contrast.py)

**Reject the new detector.** Learning which color contrast to use improved timely release evidence in a stationary simulation. It also classified five additional substituted balls and one additional hidden-support case as releases. No controller used these decisions.

## Four missed releases in CL869

On 86907, 86914 and 86915 a candidate descent appeared in both cameras but the original two-strip test repeatedly lacked a support edge. On 86928 the departures were 69 ms apart, outside the 60 ms limit. Keep that timing check. The learned projection identified 86907 and 86915 before first contact. Across the CL864 broad and CL869 original histories the original recognized 25 of 32 releases before contact vs 29 for the learned projection and 29 for color only. All eight waits remained quiet. Prefix replay checked the original marks, permission and delivered commands. The archive ends at the original decision or 300 ms after release on missed drops.

## Fresh scenes, with the CL816 continued fall veto

| Channel | Timely / 32 | Late | Missed | Incorrect / 80 | Hidden support | Substitutions | Identical twins / 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original BGR | 11 | 3 | 18 | 15 | 3 | 12 | 5 |
| Remove brightness | 11 | 2 | 19 | 12 | 2 | 10 | 4 |
| Mean difference | 18 | 4 | 10 | 21 | 4 | 17 | 7 |
| Local discriminant | 19 | 4 | 9 | 21 | 4 | 17 | 7 |

On the same delivered images, fit the upper and lower portions of each original strip at each stationary lock. Project onto their difference of mean colors after weighting by the inverse of pooled within-region covariance plus 25 times identity. Normalize to unit length. Keep the original contrast threshold, tracking, separation checks and both cameras. The mean control skips inverse covariance. The learned method preserved every originally timely release but seven of eight gains came from just two scenes. Excluding the continued veto it made 26 false grants vs 19 original. None of the methods verified a still, carried, falling-with-hand, slipping or near-distractor control after the veto.

Fresh test cases shared eight simulated seeds with varied scene and grip appearance. Identical zero-offset twins are omitted from the 80 negatives. Their full rendered image digests and public decisions match those of the corresponding ordinary drops, illustrating [CL824](../cl824_support_witness/README.md)'s observability problem. No image-only identity or physical safety conclusion follows. No live settings or motion permissions changed.

Run `python -m scripts.continual.local_contrast_panel` and `python -m scripts.continual.local_contrast_score` with the CL869 dependencies. Final generation used 222.23 Python CPU seconds excluding Node.
