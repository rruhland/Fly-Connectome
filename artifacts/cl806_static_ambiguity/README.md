# CL806 · Different tool tilts can give identical Ready images

[Protocol](PROTOCOL.md) · [Evaluator](../../scripts/continual/static_ambiguity.py) · [Frame comparisons](results.json) · [Tests](../../tests/test_static_ambiguity.py)

**All 3,072,000 paired pixel locations matched exactly.** A change in grip
and a change to both cameras gave the same five empty side and five empty
wrist images, despite requiring opposite corrections to level the simulated
paddle. This rules out guaranteed identification from this static input
under unrestricted camera mounting changes. It does not measure how often
such changes occur or how often a ball can be kept aloft.

| Stationary setup | Tool pitch | Rotation of both cameras about the face center | Median apparent side angle |
|---|---:|---:|---:|
| Common reference | +2° | 0° | +3.758° |
| Change tool alone | −2° | 0° | −0.534° |
| Change cameras alone | +2° | +4° | −0.534° |

The [black-face detector](../../scripts/continual/desk_marks.py) returned
a valid ellipse on all 15 side images. Compared with the reference, each
changed setup differed by 15,556–15,683 pixels per side image and
27,644–27,761 per wrist image. The camera change rotates each optical
center and all its axes in the [CL798 convention](../../scripts/continual/unseen_mount.py).
The two lenses have different centers. This requires repositioning the
wrist lens relative to the gripper as well as moving the external camera.
It is a constructed counterexample, outside CL803's fixed-camera histories.

## Why the images coincide

In the [CL802 empty view](../../scripts/continual/learned_ready.py) the
hand and ball are absent. At the [rest origin](../../scripts/continual/flexible_desk.py)
the blade has zero flex. Let Q be the +4° rotation that maps every point X
on the −2° tool to the +2° tool, including its handle. Write E for a lens
center and A for the matrix of its row axes. Replacing E by QE and A by
AQᵀ gives identical camera coordinates because AQᵀ(QX − QE) = A(X − E).
This holds for either focal length. The [renderer](../../scripts/continual/desk_cameras.py)
draws the background directly in image coordinates. Its lines stay fixed
when the lenses turn. The remaining geometry moves with the blade.
Equal exposure times, noise and frame indices then produce identical
decoded BGR images. Coupling noise demonstrates equality without relying
on a particular noise realization to reveal a label.

At first use, or after the same earlier history, the two cases therefore
lead to the same estimate. If the alternatives are equally likely, the
average of |x − 2| and |x + 2| is at least **2°** for every estimate x.
At most **one half** can be within 1°. Randomization independent of the
hidden change cannot improve those bounds. Abstention avoids choosing
a sign at the expense of coverage. The bounds concern tilt estimates,
not a required action or a success rate on drops.

## What would break the ambiguity?

A fixed wrist mounting or a visible point fixed to the room generally
breaks this particular equality. The tests check both with projected
points. A recognizable fixed feature can reveal camera motion without
establishing which direction is vertical. The
[pinned real observer](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/ready_views.py#L374-L400)
can register textured backgrounds to a prior keyframe and retain ellipse
shape. That makes a check of **relative** camera movement possible.
A prior vertical, independent gravity cue or evidence from movement
would still require its own test. The
[Desk 65 extracts](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/README.md)
do not include the raw views needed for this image comparison.
No real-world inference, controller change, commands or hardware use.

## Reproduce

Run from the repository root with the CL775 Python environment and one
BLAS thread. This run used Python 3.12.14, NumPy 2.5.4 and OpenCV 4.12.0.
The exact image hashes can depend on image libraries. The test compares
the actual arrays within a run and rejects even a one-pixel mismatch.
Two generations and three passing tests cost about 3.57 CPU seconds
including interpreter startup. Both generations produced identical JSON.

```sh
python -m scripts.continual.static_ambiguity
python -m pytest -q tests/test_static_ambiguity.py
```
