# CL562 · Disconnected rehearsal of the mount-aware motor

[Protocol](PROTOCOL.md) · [File-only tool](../../scripts/continual/mount_guard.py) · [Fault tests](../../scripts/continual/mount_guard_score.py) · [Evidence](results.json) · [Recording format](../cl495_guarded_read/README.md) · [Physical protocol](../so101_first_drop/REAL_TRIAL.md)

**No hardware access or command export.** In a separate process with a stationary roll estimate and an unchanged mount and starting pose, run the following command on a private recording. Supply a measured conservative bus allowance in nanoseconds and the estimated roll in degrees. Repeat with `--role frozen`. The tool accepts only finite estimates within ±2° for this rehearsal. This narrow software range says nothing about physical safety. Use [CL551](../cl551_consumed_guard/README.md) for the earlier motor.

```sh
python -m scripts.continual.mount_guard /private/recording --role online --bus-ns "$BUS_NS" --roll-deg "$ROLL_DEG"
```

CL562 uses the initial quantized encoder, stationary optical roll estimate, compact inverse and actual packet exposure timestamps. The fixed roll replaces the simulated survey. Its external measurement must be consistent with the encoder pose. [CL557](../cl557_grid_pose/README.md) is a diagnostic. It cannot verify camera registration or a taped paddle under load. The rehearsal only prints timing, counts and stop information. It cannot stop a physical arm.

On four CL560 online and four frozen recordings the tool matched all joint changes exactly after initial setpoint alignment. Using 3 ms computation, 2 ms bus allowance, simulated packet readiness at 60 ms after exposure and encoders available 4 ms after sampling, minimum slack was 1.67 ms. All 32 injected motor or bus stalls stopped at the affected exchange. All eight cases with encoder readiness delayed until the write stopped at tick two before movement.

Across five measured motor replays per tape, all 40 completed. Online peak calculation time was 2.081 ms with minimum slack 2.585 ms. Frozen peak was 1.986 ms with minimum slack 2.680 ms. The worst concurrent simulation timing was much slower. These host measurements use recorded estimates, exclude camera computation and actual transport, and depend on load. They do not establish physical readiness, startup motion, tracking reliability or clearance. The rehearsal cannot determine the physical outcome of commands different from a recording.

Run `python -m scripts.continual.mount_guard_score` for the simulated regression. Primary, 3.39 CPU seconds.
