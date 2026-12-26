# CL1178 · Can earlier images make the first drop useful?

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/frame_age.py) · [Motor selection](../../scripts/continual/frame_age.cjs) · [Replay](../../scripts/continual/frame_age_score.py) · [Results](results.json) · [Tests](../../tests/test_sustained_motion.py)

**Two of four setups earned a powered hit on the very first drop. Neither sustained it.** On all 32 repeated drops, earlier images gave [drive](../cl1177_opening_drive/README.md) more opportunities to act. The [wide](../cl1175_soft_mount/README.md) controller still earned one more total hit. Both kept updating.

Reduce both simulated exposure ages by 20 ms with a floor of 25 ms before wrist jitter. Keep arrival cadence, drop conditions, startup, joint limits and permission to start. Check the shared prefix of frame arrival times and the full episode's sensor ages. The learner gets no lag labels. This measures combined camera sensitivity. It cannot isolate the benefit of either camera, establish a physical latency setting or measure the contribution of learning alone.

| Controller and frame age | Median lead ms | Median deadline error ms | Powered first | Powered second | Both | Powered total | Median / best run | Flags / 36 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Drive original | 43 | −16 | 2 | 6 | 1 | 10 | 0 / 2 | 10 |
| Drive fresher | 72 | −16 | 7 | 5 | 2 | 15 | 0 / 3 | 6 |
| Wide original | 44 | −16 | 0 | 14 | 0 | 15 | 0 / 2 | 7 |
| Wide fresher | 72 | −17 | 0 | 13 | 0 | 16 | 0 / 2 | 8 |

Lead runs from first motor readout to physical contact. Negative deadline error means the forecast was early. Drive had at least 70 ms on 16 drops vs six before. The two first-offer hits on 117510 and 117528 each had 67 ms. On the weakest ball drive powered two openings and zero second contacts. On all balls the only powered firsts that continued to powered seconds were 117515 and 117533. Drive gained 0, 3, 1 and 1 hits by setup, retained both existing second–third pairs, and lost the powered second on 117535. Matched rapid turns fell from 2.32 to 2.22/s. Wide lost the second on 117506, gained two second–third pairs and reduced rapid turns from 2.34 to 1.73/s.

Both controllers reduced missed starts from two to one, with a new miss on 117522. Both added a new preparation flag despite the lower aggregate for drive. Held descents stayed inactive. Neither qualified. Next estimate how much useful paddle motion the joints can deliver at each of the next two contacts given the available observation time. Preserve full sequences, including the drops where an early lift prevents recovery.

Run `python -m scripts.continual.native_batch frame_age 0 1 2 3` then `python -m scripts.continual.frame_age_score`. Generation 288.42 and replay 83.02 Python CPU seconds.
