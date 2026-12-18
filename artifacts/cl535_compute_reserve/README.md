# CL535 · Leave compute available and keep an independent stop

[Plan](PROTOCOL.md) · [Resource test](../../scripts/continual/compute_reserve.py) · [Evidence](results.json) · [Camera test](../../scripts/continual/compact_rgb.py) · [Camera evidence](rgb.json)

Keep the compact updating motor on a dedicated logical CPU while changing the number of competing replays. The shared quota is 400 ms per 100 ms interval. With four other workers, the five visible CPUs can consume this before the end of an interval. Measure the actual cgroup counters around 1,340 simulated writes per block. Counters cover the entire group.

| Competing workers in run order | Throttled intervals | Late | Peak ms |
|---|---:|---:|---:|
| 4 | 5/6 | 4 | 17.94 |
| 2 | 0/4 | 1 | 65.34 |
| 2 | 0/4 | 0 | 2.17 |
| 4 | 4/5 | 4 | 27.06 |

Both lighter blocks had fewer throttled periods and fewer late writes. The worst stall happened without a recorded throttle. CPU quota is one contributor. The source of that single stall is unknown. Keep the control process separate from heavy research workloads and test end-to-end timing under the actual intended deployment load. No latency guarantee.

## Disconnected image test

Verify image hashes on two local CL466 synthetic recordings. Run the [CL534 wrapper](../cl534_compact_guard/README.md) using measured optical and motor computation, simulated camera transport of 25–35 ms, and the preceding wrist-phase encoder assumed ready after 4 ms. Both proposed movement at tick ten. The first recording yielded 97 paired readings, 18 external only and two missing. It stopped because of stale input at tick 234 of 237. The second yielded 87 paired readings and seven external only and reached the end of 192 ticks. Minimum estimated write slack through these prefixes was 8.32 ms and 9.72 ms with 2 ms for communication. These are old fixed recordings. The ball and body cannot react to the proposed changes. No flight count or physical motion follows.

Run `python -m scripts.continual.compute_reserve` on Linux with five available logical CPUs. For the private CL466 captures use `python -m scripts.continual.compact_rgb /private/center /private/changed`. Primary, 7.93 total stress-test CPU seconds plus 2.94 CPU seconds for RGB.
