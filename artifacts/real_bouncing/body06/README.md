# Body 06 · Multiple poses reveal large changes in paddle roll

[Protocol](PROTOCOL.md) · [Development](dev.json) · [Held panel](test.json)
· [Estimator](../../../scripts/continual/bounce_mount.py) ·
[Evaluator](../../../scripts/bouncing/mount_score.py)

The coarse screen passed on these rendered movements. The estimator
recovered the sign on all four held rotations. Median absolute error was
3.98° with a maximum of 4.86°. There is a consistent positive bias.
The original mount was estimated at +3.05° and the other development
rotation (+35°) at +36.61°. Do not treat this as precision alignment.

| Held change | Estimated | Error | Visible outlines |
| ---: | ---: | ---: | ---: |
| −40° | −35.70° | +4.30° | 123 |
| −20° | −15.14° | +4.86° | 128 |
| +20° | +23.00° | +3.00° | 127 |
| +40° | +43.66° | +3.66° | 127 |

The joint table/wrist camera fit from Control 05 provides the fixed lens.
Each red ellipse provides three entries in a projected symmetric shape
matrix. Across measured poses, a robust linear fit estimates six common
entries in the tool frame. The shortest principal axis gives the plane
normal up to sign. Report the closest face to the original within ±90°.
The thickness ratio is a signed diagnostic of the unconstrained fit and
can be slightly negative. It is not a physical thickness measurement.

The separate CL556 shape stress rasterizes round and oval outlines with
finite thickness on the same joint sequences. The worst absolute error
was 2.85° over the held poses, including half a degree of lens rotation.
This stress uses an independent pinhole model and constructed silhouettes.
Its reduced errors do not establish robustness to real handle occlusion,
lens distortion or the approximate physical tool frame.

```
python -m scripts.bouncing.mount_score --dev
python -m scripts.bouncing.mount_score
python -m pytest -q tests/test_bounce_mount.py
```

The evaluator changes TT19 grip twist and counterturns the initial wrist
to keep a similar intended blade plane. Only encoder and RGB observations
reach the estimator. No hidden angle or initial-pose lookup enters it.
The field of view changes along with the wrist. This study does not
test recovery from starting with an already tilted paddle. A physically
level pose recorded on the local rig would suggest a substantial difference
from the table mount. A single reported pose cannot validate a grip
correction, and no physical parameters from that pose were installed.
