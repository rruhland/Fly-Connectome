# CL179 · The gripper camera rarely saw the incoming table ball

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/event_pairs.py) · [Learning rule](../../scripts/continual/event_transfer.py) · [Evaluation](../../scripts/continual/event_transfer_score.py) · [Results](results.json)

The close gripper pose gave two RGB teaching detections on 63 practice pairs. **Neither yielded a usable positive and negative patch set.** The model therefore abstained throughout testing. On the other five trajectories, only five of 105 frames showed any ball pixels on each camera. RGB localized all five. The simple polarity rules missed them all. The nominal and shifted poses saw the same five frames. This extends the [CL004 single example](../cl004_compact_view/README.md). Incoming table visibility in this posture is a separate problem from tracking a drop above the racket.

The lens was attached virtually at (+6, +54, −35) mm in the gripper frame pointing approximately along the fingers, at 124° vertical field of view. We repeated the five tests with a rotation vector of (−3°, +4°, −8°) and a 6 mm aperture shift. The compact board, cable and bracket were omitted in rendering and extended supports hidden, leaving dynamics unchanged. This approximates the user's mounting example. The actual lens position, self-occlusion and inertia remain unmeasured.

The 4,019 archived commands reproduced native events and placements. Public evidence for training was RGB detections and signed log-luma changes between 30 Hz frames. Public event input for testing used only the latter. This is a frame-derived proxy with no asynchronous timing. Masks and rotations grade the results. Game 1 missed the ball and contributes 22 pairs. No trajectories were dropped. Replay and scoring used 50.37 CPU seconds. [CL180](../cl180_visible_events/README.md) repeats the comparison with a previously successful viewing angle.

Run `python -m scripts.continual.event_transfer_score` to verify and rescore. The event_pairs module regenerates the images as signed maps, public detections and grading masks with MuJoCo EGL on core 1.
