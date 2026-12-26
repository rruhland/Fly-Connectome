# CL1181 · An extra second to align before the ball appears

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/ready_span.py) · [Preparation](../../scripts/continual/ready_span.cjs) · [Replay](../../scripts/continual/ready_span_score.py) · [Results](results.json) · [Tests](../../tests/test_launch_play.py)

**The old preparation could use its entire travel budget just getting back to neutral.** On the first offers of two installations, the predicted mount was −3° and all three pitch references remained at zero. The arm starts the return at the actual endpoint of the earlier calibration or game. The existing reference guarantees reach within 30 exchanges at one count each. The updated experiment uses a second 30-exchange interval with the same image estimate. Each stage retains the original speed, lead and 18-count posture limits. All 60 measured steps contribute to joint learning and move the simulated paddle before presentation. The wait comparison holds the first stage endpoint for the same extra second. Anchor uses both intervals with the initial grip estimate and subsequent wrist differences, omitting past ball-flight associations. All three keep the active opening and camera setup from [CL1178](../cl1178_frame_age/README.md).

| 32 releases | Mean tilt error at drop ° | Median lateral speed mm/s | Second contacts | Powered first / second | All hits | Preparation flags / 36 |
|---|---:|---:|---:|---:|---:|---:|
| Align | 1.13 | 106 | 24 | 6 / 6 | 14 | 3 |
| Wait | 2.16 | 132 | 22 | 7 / 5 | 14 | 0 |
| Anchor | 1.82 | 125 | 23 | 7 / 5 | 13 | 2 |
| Original drive, one second | 2.09 | 128 | 22 | 7 / 5 | 15 | 6 |

Tilt error uses the sum of the public pitch angles at release plus the simulated attachment angle for grading. Speed is the absolute first departure component along the shaft. The second stage changed 14 of 32 postures. On eight drops just after remount or restoration, mean tilt error fell from 3.18° to 1.05° vs wait and all eight reached second contact vs six. On the four first drops it fell from 4.18° to 2.55°. Three powered openings vs two. None of the four balls reached second contact in either condition.

Align kept every prior powered second and pair vs wait, lost openings on 117503 and 117530 and added three preparation flags. Mean matched rapid turns fell from 2.99 to 2.61/s vs wait but increased from 2.24 vs the one-second drive. All missed one release and held descents stayed inactive. The median run was zero throughout. Do not adopt the longer wait as a general improvement. [CL1182](../cl1182_grip_range/README.md) checks a separate limit in the camera estimate.

The initial simulation attempt encountered a circular callback before any completed histories. Restoring the original optical callback after loading the reference helper fixed the registration. Run `python -m scripts.continual.native_batch ready_span 0 1 2 3` and `python -m scripts.continual.ready_span_score`. Completed generation 416.74 and replay 130.61 Python CPU seconds.
