# CL520 · Packet readiness and actuator write are distinct times

[Plan](PROTOCOL.md) · [Checks](../../scripts/continual/expiry_margin.py) · [Evidence](results.json) · [Disconnected adapter](../../scripts/continual/guarded_exposure.py)

Use all [CL516](../cl516_exposure_clock/README.md) and [CL517](../cl517_clock_transfer/README.md) online observation histories. Keep the 66.67 ms write. At 60 ms readiness every proposal through the stop matched the simulation after rounding the initial encoder reference. All four CL517 and six CL516 tapes completed. Two familiar diagonals stopped on stale vision at tick 346 of 349 and tick 200 of 360. Their original game scores cannot be claimed for this guarded controller. At 70 ms readiness every packet misses its assigned write. All 12 startup checks stopped at tick nine with zero movements.

This is conditional on the assumed completion times. There are 6.67 ms between the first assumed completion and write for motor processing and any further exchange work. [CL522](../cl522_write_latency/README.md) measures the motor alone. These recordings test reissue and expiry offline. They do not establish a physical timing budget.

Run `python -m scripts.continual.expiry_margin` under CL519 settings. Primary, 1.62 CPU seconds.
