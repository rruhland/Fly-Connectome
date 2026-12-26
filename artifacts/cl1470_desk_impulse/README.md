# CL1470 · Can the recorded cameras show a change between two rebounds?

[Retrospective protocol](PROTOCOL.md) · [Reader](../../scripts/continual/desk_impulse.py) · [Results and windows](results.json) · [Tests](../../tests/test_desk_impulse.py)

**Five of eight [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) activations give an approximate second velocity change.** The [CL1456](../cl1456_handle_reach/README.md) first-flight cue is available on all eight. The second cue has mixed signs. Even in simulation, referencing the moving paddle can reverse a sign. Keep the measurement exploratory. No physical impulse, opening alignment or benefit from learning can be verified here.

## Estimate from the public side marks

[CL1469](../../scripts/continual/second_impulse.py) identifies the first upward speed above .28 m/s after each descent below −.28 m/s. From each ascent start it fits a horizontal speed using the following 125 ms, requiring at least 60 ms coverage and no gap over 85 ms. The signal is second speed minus first in m/s. The fitting window also includes later level or descending marks. It can outlast a small hop.

| Attempt | Moving face | Approximate fixed reference at 40 ms | Why absent |
|---|---:|---:|---|
| 51 | −.218 | −.149 | |
| 52 | — | — | No qualifying second ascent |
| 53 | — | — | Only 32 ms in first fit |
| 54 | +.054 | +.070 | |
| 55 | −.124 | −.065 | |
| 56 | — | — | No qualifying second ascent |
| 57 | −.073 | −.028 | |
| 58 | +.082 | +.079 | |

The first column uses the horizontal offset and vertical gap times .020 m per held radius. For the second add blade travel interpolated from earlier measured joints at the frame stamp less assumed exposure age. Use the archived five-joint height and [local pitch tangent](../../scripts/continual/blade_learning.py) horizontally. Assume the image and tangent increase in the same direction. Changing age to 20 or 60 ms or reversing the horizontal correction at 40 ms preserves those five signs. Absolute ball pixels, tip orientation, camera roll, support marks, compliance and actual lag remain uncertain. A different camera orientation can reverse the interpretation of image direction.

Use frame seconds for velocity differences and read time for availability. Activation begins on read zero, including any mark stamped before that read. Seed vertical differences with available previous marks. The half-second clock offset follows CL1456. A missing point, implausible size outside the open .5–1.85 radius range or interval over 85 ms breaks the velocity pair. Keep recorded reconstructed points with both coordinates. This gives 172 active velocity packets. Accepting all otherwise suitable coordinates gives 192 and the same five results. Requiring a wrist mark gives three. Filtering on the old observer's retained state also gives three. Neither flag identifies an active read.

## Compare references on [CL1442](../cl1442_renew_motion/README.md)

Reconstruct the original stationary five-mark reference. Verify each simulated optical packet against the archived input. Then keep the same release, measurement scale, active intervals and frames, using the current observed face where available. Apply the same CL1469 function to both. Errors compare the two signals on common cases.

| Online panel | Fixed reference | Moving reference | Same sign / shared | Mean absolute difference |
|---|---:|---:|---:|---:|
| Original surfaces | 24/32 | 21/32 | 19/21 | .03495 m/s |
| Livelier surfaces | 21/32 | 21/32 | 21/21 | .01420 m/s |

On the original surfaces the moving reference missed 142010, 142016 and 142017. It turned negative to positive on 142024 and 142026. No signal appeared in the four inactive holds on either panel. These are repeated development starts. An inactive filter on a held offer cannot test release safety. There was no arm intervention or new scoring.

## Reproduce

Use the original Git object and CL1442 archives. The command without `--verify` generates results if the destination is empty. Generation .75 Python CPU s and verification .40 s excluding imports, initial exploratory checks and tests. Four focused tests passed.

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.continual.desk_impulse --verify
.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_desk_impulse.py
```
