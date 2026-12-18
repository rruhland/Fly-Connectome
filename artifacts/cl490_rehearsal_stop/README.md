# CL490 · Initial reference precision prevented a valid stop test

[Plan](PROTOCOL.md) · [Expiry check](../../scripts/continual/rehearsal_stop.py) · [Grading](../../scripts/continual/rehearsal_stop_score.py) · [Results](results.json)

End file-only replay on the first expired track, before any new reading can restart it. Use time since the outside exposure behind the most recent complete visual packet. End after 100 ms without fresh evidence or at 150 ms if no track was acquired. Reject any movement before the first valid packet. These thresholds model 50 ms delivery. The program simply ends its rehearsed command stream. It cannot stop a physical motor.

**Both starts were rejected at tick zero.** The first simulated command rounded the initial continuous joint reading by up to .267 encoder counts. None of the blackout trials reached the intended test. The mechanical `stopped` field is vacuous here. Discard it. [CL491](../cl491_encoder_start/README.md) checks actual activity before loss and models the precision available to a physical encoder.

The [ROS 2 differential drive controller](https://github.com/ros-controls/ros2_controllers/blob/master/diff_drive_controller/src/diff_drive_controller.cpp#L122-L138) checks the timestamp every cycle even if a command remains in memory (blob 73c7d07e). Its velocity braking semantics do not establish what a loaded position-controlled arm should do. [LeRobot SO follower](https://github.com/huggingface/lerobot/blob/main/src/lerobot/robots/so_follower/so_follower.py#L191-L218) can cap a request against a newly read position and returns what it sent (blob 76f77319). That comparison prompted logging the difference between the proposed position and measured encoder, distinct from limiting consecutive reference changes. No physical limit inferred.

Use CL489 settings, run `python -m scripts.continual.rehearsal_stop_score /path/center /path/changed`. Primary, 3.79 CPU seconds.
