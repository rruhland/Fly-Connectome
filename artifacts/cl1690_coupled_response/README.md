# CL1690 · Can the motion of one joint predict recoil on another?

**Average position improved modestly. All six observed abrupt shoulder turns were missed.** Three were under unchanged commands. Do not use this fit to relax the simulation of unsettled motion or to change the device.

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/coupled_response.py) · [Results](results.json) · [Public source](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv)

Start with the CL1271 elbow correction. From each completed movement accumulate normal equations for residual joint positions, stacking twice the first differences underneath. Encode the age of each target increment using its acknowledgement and the encoder read clock. Fit nine time knots per input and output, with ridge weight one on the same axis, four on other axes and a second-difference penalty. The correction vanishes at the final knot in the constrained model. Hold the estimate constant while predicting all of a movement. Score it before adding that history.

Use Desk 65 movements 41–50 as prior experience and report the mean of eight movement errors on 51–58, all previously inspected. The frozen arm retains the fitted R7 correction and cold discards only that correction. Models have access to historical commands and read times throughout prediction. Step is error in the change per read. Lift uses the existing linear projection from joint errors. Early covers the first five steps.

| Model | Position ° | Step ° | Lift mm | Early ° | Extra turns |
|---|---:|---:|---:|---:|---:|
| CL1271 elbow | .2058 | .0912 | 1.761 | .0937 | 1 |
| Independent | .2020 | .0886 | 1.741 | .0846 | 1 |
| Unconstrained | .1951 | .0884 | 1.886 | .0840 | 1 |
| Transient carry | .1960 | .0899 | 1.783 | .0835 | 2 |
| Frozen | .1950 | .0932 | 1.756 | .0861 | 1 |
| Cold | .2000 | .0896 | 1.785 | .0796 | 5 |
| Reverse cross terms | .2739 | .1504 | 2.353 | .1575 | 16 |
| Erase cross terms | .2208 | .1064 | 1.923 | .1096 | 4 |

Prior learning reduced the first position error from .1737° to .1648°. Later updating averaged .2004° against .1993° frozen. The carry advantage over CL1271 survived 8/8 single omissions for position and 7/8 for steps, with fits unchanged. Nominal clock carry position was .1967°. Reversing or deleting fitted cross terms can disrupt the fit even if the independent model also works well. These correlated historical commands cannot demonstrate a causal cross-axis recoil or improvement in physical play. About .08 CPU seconds for the estimator. Reproduction requires the pinned public Git object above.

### Reproduce

Use a separate checkout with this study's outputs absent and Markdown retained. Keep the input studies intact. From the repository root with the existing Python, OpenCV, C++, EGL and Node environment, run

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.coupled_response
.venv/bin/python -m pytest -q tests/test_coupled_response.py
```
