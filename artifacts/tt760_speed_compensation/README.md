# A faster late hit did not help slow arrivals

Hold TT755's relative wait, actual delayed incoming measurement and encoder feedback fixed. Request extra blade velocity normal to the face for a slow incoming ball, with a target slope equal to 0.84/1.84 times the shortfall from 3.7 m/s. This uses the approximate restitution from the learned controller's strike forecast. Use a bounded movement inverse as for TT758. Exact original delayed tapes and decisions matched the archived controls.

**Five of 11 legal before and after.** Reversing the speed change reduced that to three. None of the three originally descending shots were rescued. All 33 tapes reproduced the native award, duration and events. This isolated historical test uses archived camera readings through release. Stop the late compensation path. The requested change in blade velocity was a target and may have been unattainable.

[Protocol](protocol.json) · [Report](summary.json) · [Code](../../scripts/experimental/tt760_speed_compensation.py). Used 183.2 worker CPU seconds. Use [TT756 commands](../tt756_motor_replication/README.md) with `m=scripts.experimental.tt760_speed_compensation`.
