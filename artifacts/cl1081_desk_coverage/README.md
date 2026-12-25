# CL1081 · A similar frame rate hid much longer simulated flights

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/desk_coverage.py) · [Results](results.json) · [Tests](../../tests/test_desk_coverage.py)

Apply [CL795](../cl795_desk_landmarks/README.md) to the first two visible low points in the fixed camera after activation. On the [eight public R8 recordings](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65), each low is an observed local minimum in the ball to face gap. It requires a subsequent frame. These measurements cannot determine actual contact time or release permission.

| Median | Desk 65 | CL1072 carry | CL1080 original | CL1080 combined |
|---|---:|---:|---:|---:|
| Both lows observed / activated | 8/8 | 24/24 | 25/26 | 25/26 |
| Frame spacing (ms) | 32 | 32 | 32 | 32 |
| Host read minus frame stamp (ms) | 15.3 | 21.4 | 21.0 | 21.0 |
| Interval between lows (ms) | 224 | 304 | 304 | 304 |
| Signed drift (ball radii) | 2.41 | −.07 | −.03 | −.11 |
| Rise (ball radii) | 2.19 | 4.49 | 4.87 | 4.87 |

Each simulated panel contains 32 offers. The desk recordings only include activations. Median fraction of usable marks over the first 450 ms was one throughout. The desk minimum was .929 vs one in simulation. Host timestamp difference excludes the camera's internal exposure and processing delay.

At a joint tolerance of 32 ms and one radius each for signed drift and rise, only three of eight desk activations had any CL1072 match. Just two matched either CL1080 player. The adjacent-frame check with unchanged lows preserved those counts. Doubling tolerances covered five and four respectively. No first offer matched at the original tolerance. All CL1072 matches came from one simulated episode (107222) and all CL1080 matches from one (108032). Both achieved just one active hit. Differences in opening behavior, apparatus, ball, camera and selection of the recordings all matter. These are historical observations of an earlier controller.

[CL1082](../cl1082_short_desk/README.md) tests a harder exposure distribution. Keep uncertainty about the cause. Run `python -m scripts.continual.desk_coverage`. Python CPU 1.96 s for the final pass.
