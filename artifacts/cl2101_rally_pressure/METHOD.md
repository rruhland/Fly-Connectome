# Acquiring the movement and reproducing the comparisons

## Exposure and observation

The actor sees the current assisted camera packet, five encoder angles, desired reference, original cue forecast, previous public measurements and ordinary command. The cue forecast predicts lateral position, height, time and velocity at the −1.53 m plane. All horizons below use 60 Hz controller reads. Each qualifying arm movement can supply a teaching label from late public camera packets and the measured face-plane crossing. No detected crossing means no label. Recovery or 46 commands ends the public record. The chronological version adds examples from won and failed attempts in order. Because the comparisons use archived cuts, the new example comes from the actual historical approach. The next comparison starts from its own historical cue. This is a local action comparison, with no claim that a changed trajectory would produce the same later updates, strategy or match length.

## What was learned

The prior uses all 438 CL2017 movements, of which 402 have public crossing labels. At +8 and +12 a local linear readout predicts signed horizontal and vertical crossing errors and a six-dimensional correction to the incoming forecast. A separate least-squares inverse relates earlier reference motion to achieved encoder lag. The practice movement uses previously successful measured postures, contact rates and forward departures, with timing from the public crossing. For each query the teacher favors a local demonstrated configuration. Its offline objective fits optical contact and exit direction, a minimum useful forward speed derived from similar departures, arrival time, reach and rate limits. The position control retains neighboring joint rates instead of fitting the outgoing effect. Neither approach is available as an online planner.

The direct bank has 25,193 perturbed earlier public states. It interpolates posture, velocity and timing from 120 neighboring cases, downweighting incompatible postures and costly teacher fits. A smooth integrated rate transition targets that state while compensating estimated lag. It issues five bounded rates. No branch name, score, case identifier, native pose, future ball position, teacher solve or trajectory search enters selection or issue.

After the warning-only and teacher stages, development compared two strategies.

* **Pooled warning** responds at +8 or +12 to an estimated gap over 75 mm. It also responds if the prior crosses that threshold and the current estimate has over 55 mm along the same direction. An unsupported +8 proposal leaves +12 available. The direct read requires a neighboring squared distance below one, practice cost below 15, nine to 27 reads until learned contact and more than 20 mm optical edge clearance at the intended pose and three reads before it. These checks operate on the learned code, before commands. Both forecasters use only prior public experience. The frozen comparison disables new writes in this module, while preserving the pooled calculation.
* **Immediate response** applies the same pressure readout when the initial descending shoulder and elbow reference error has norm above .20 rad and the forecast arrival exceeds 1.08 m. That stress condition came from development. The controller begins on the measured arm and pays off the existing reference displacement over six reads. At +8 it observes the changed encoders and incoming camera, before any hit in these tests, then reads the direct motion again. This comparison uses the native changed joint trajectory. Controls omit either this second read or the initial displacement compensation. In the combined comparison, immediate eligibility takes precedence over a later pooled trigger. Both are fixed before later evidence. There is no hindsight choice between overlapping cases.

## Safety and controls

Each distinct change has nominal and ±1 mm fixed-command grades. Stable means all three succeed. Full nominal 480 Hz geometry is checked through 46 commands or native end, preserving short records. The native reference includes all original writes through separation. The new movements continue through their own ends, without claiming recovery. Identical comparisons reuse the same native result. Unchanged development records use the [CL2094 matched comparator](../cl2094_rally_contact/matched.json.gz), with exact equality checked on every newly replayed overlap. Later CL2095 comparisons have fresh comparators throughout. The packaged reader independently repeats each eligible changed command with the observed prefix and the new trajectory's encoders. Subsets and results include prior winners at risk, missing crossings, rejected proposals, historical short runs, openings, early exchanges, true misses and failed hits. No new game or launch is involved.

## Integration

The optional [public wrapper](../../scripts/continual/rally_pressure01_player.py) loads the existing optical model, [practice bank](prior.npz) and [calibration](calibration.npz). The wrapper takes no arena handle. Acquisition is complete before construction. Memory belongs to the ordinary learner and survives match boundaries. Use independent memories for paired tests. For a controlled integration test, the construction is

```python
from scripts.continual import rally_pressure01_player as pressure
from scripts.continual import rally_continuation95 as app

skill = pressure.load(files)
ordinary.pressure = pressure.Memory(skill, writes=True, mode="pooled")
Controller = pressure.extend(app.Controller)
```

Use the extended class in the same factory as CL2095. Use `mode="load"` for the immediate response in isolation or `"combined"` to give it precedence. Setting `writes=False` freezes only the new public map. Start a new memory once per learner. At the end of each game, call `ordinary.pressure.finish()` on both launch and reissue before recording `ordinary.pressure.signature()`. The wrapper flushes completed windows at ordinary recovery, point resets and 46 writes. The actual learner writes from the arm that really moved. Missing observations and incomplete windows are retained without fabricated labels.

The historical diagnostic reissues the full changed tape. The wrapper releases to ordinary recovery on its own signal. Its full-game integration has not been tested. A continuation would need to verify all ordinary request times, actual post-contact separation, command and state reissue, competitor behavior, recovery, clearance and writes from the altered histories. Preserve the original archived evidence.

## Provenance

The protocols are [initial](PROTOCOL.md), [teacher](MOTOR.md), [distillation](DISTILL.md), [support](SUPPORT.md), [transfer](TRANSFER.md), [early response](LOAD.md) and [diagnostic lock](DIAGNOSTIC.md). For reproduction in an isolated copy, keep all earlier source histories and dependencies and an empty result directory with these protocols. Use the repository virtual environment, CPU 0, one numerical thread, EGL and the project public camera imports. Output writers use exclusive creation to preserve evidence. Under `scripts.continual.rally_pressure01_`, run the modules in this order.

1. Run `archive`, `pilot`, `distill`, `develop`, `support` and `load`.
2. Run `transfer develop`. Its final all-clear assertion intentionally fails on the inherited violation after it creates development and reissue evidence. Keep that failure visible. Run `confirm lock` for the separate diagnostic permission. The lock checks the exact inherited event and rejects any new event or nominal displacement.
3. Run `transfer transfer`, `confirm additional`, `pack`, `diagnostic`, `evidence development` and `evidence transfer`.
4. Run `pytest -q tests/test_rally_pressure01.py`. Check the pinned artifacts with `sha256sum -c --quiet artifacts/cl2101_rally_pressure/files.sha256` from the repository root.

The live mode is present to support research. No training state, launcher, roster, game rule, physics or user-facing player was changed.
