# TT75 forward-only observation contract

At control step n, public simulation time is t_n = n/60 seconds. Let q_n be the actual six own joint encoders and r_n the previously issued six references. Let o_n^S = (p_n^S,v_n^S) be the original standard track when its existing visibility/age gates permit a motor query.

The motor policy continues to receive exactly its training representation:

```
field base       b_n = Field(o_n^S, q_n)
temporal prior   T({o_j^S,q_j : n-6 <= j <= n})
fragment query   K(o_n^S, q_n, r_n)
reward archive   (n, o_n^S, q_n, r_n, issued_reference_n)
```

The ordinary frozen study does not update that archive. In an ordinary live course the existing actual-reward credit and capacity rules would apply to these same standard observations; TT75 does not replace them. No release ID, requested delivery, actual ball state, future image, native contact or evaluator result is supplied as a feature.

Independently, causal crop centers C_k at simulation times k/120 feed DenseFlight. It estimates `(p_n^D,v_n^D,omega_n^D)` jointly from only centers already observed at t_n. For an eligible planning query, the separate nominal forward model receives:

```
F_n = (p_n^D, v_n^D, omega_n^D)  when the fixed dense fit is supported
F_n = (p_n^S, v_n^S, 0)          otherwise, using the original tracker object
```

On every unsupported frame, including outbound or currently masked motor inputs, the exact original tracker object is passed through; its full flight history can still update ordinary forward-model context. The second expression above describes the angular belief of this particular course checkpoint. `artifacts/tt37/rebound.npz` contains a ReboundReadout and no `smooth_flight` entry; its filter has no rotation callback. `OpticalPlanner._refresh` initializes angular velocity to zero and `OpticalClinic.sync` overrides it only when a rotation callback exists. Therefore the original angular belief here is exactly zero. A different caller with an actual rotation callback retains that caller's original behavior on fallback. Zero angular belief does not imply the physical ball has zero spin.

The body model is unchanged: it reconstructs motion from past issued references and current/past own encoders. The ordinary motor search scores its ordinary proposals using F_n. Its actual 60 Hz signed commands, actuator bounds, body dynamics, original ball and official referee remain in force. The new installation helper wraps `engine.observe`; it does not replace the passed MPC factory, `step`, Fragments, memory, reward handling, save/load or resume.

## Camera time and execution time

The original full stereo tracker receives a global pair every other control step, 30 Hz in simulation time. At intervening 60 Hz control steps it advances its last fit; it does not receive a new full image. The extra crop host attempts a current stereo observation every 1/120 simulation second. When an ROI is available, it renders actual 192x192 images per eye at narrower fields of view. Public calibration measures 3x horizontal and 6x vertical magnification. It does not resize an old image. The ball remains unmarked.

Crop aiming uses previous optical detections only. Its full-view reacquisition is normally requested every 1/30 simulation second and is forced more often following invalid crops. The wide renderer caches the static background, not complete frames: each capture renders the current dynamic foreground, including duplicate requests at the same simulation instant. Extra crop reacquisition images do not update the motor prior's 30 Hz tracker. Missing ROI/detection opportunities remain missing samples. All requested/valid counts are recorded.

These are simulation rates, not a claim of real-time wall performance. The extra camera host executes between physical substeps and cannot look ahead. Computation pauses physical progress; the next control command still advances the arena by 1/60 simulation second. The screen8 candidate used 6,463 actual commands =107.717 simulation seconds, 12,922 stereo opportunities and 12,297 valid centers. There were 1,664 dense/4,799 fallback control decisions. Actual search starts used dense estimates at 197/278 decisions (70.9%); valid crop coverage alone would overstate usable state coverage.

The candidate's measured run was 429.73 CPU/574.20 wall seconds; its actor loops were 420.85 CPU seconds. Sensor plus fit cost 252.28 CPU seconds, 3.71 CPU seconds per actual legal offer. These run clocks start after Python module imports. The paired passive-sensor stock control used 3,386 commands =56.433 simulation seconds, 226.02 CPU/485.37 wall seconds. It acquires unused dense observations, so its timing includes instrumentation; its commands and physical scoring are stock. CPU and wall differences also reflect different point durations and concurrent machine load. The original bare-stock timing is separately preserved in the original32 receipt.

## Measured effects and unresolved attribution

The old all-channel integration scored 122 versus147 stock returns on its complete original32. On the four known diagnostic streams, all-channel scored10, forward-only21, and stock22. This supports the hypothesis that changing the learned motor representation contributed to regression; it does not establish that mechanism across the entire original32.

The sealed next8 streams scored60 versus27 with the forward-only integration: first6/8 versus6/8 and later54/60 versus21/27. Five games improved, three tied, none worsened. Both failed openings remain failures. The fixed screen rule passed and the separately reserved next24 completed unchanged, scoring88 versus113 stock with two matched opening losses and no rescues. Whole32 totals148 versus140 therefore do not qualify the combined observer. This is an isolated frozen sensor intervention, not new online motor learning or a solution to the 95% first/later goal.

This intervention changes both p/v and angular belief. Its gain cannot yet be assigned to either component. The separately completed four-way nominal attribution compares: original p/v+0, dense p/v+0, original p/v+dense spin, dense p/v+dense spin, all on the same recorded public trajectories, body observations and issued actions. The completed audit is in `attribution.md`: dense translation improves lateral/depth forecasts but worsens vertical forecasts, while spin repairs only a few decisions. It does not assign the full policy gain to either component.

The preliminary Taylor forecast/selector study omits full contact and angular dynamics. Its results are useful for p/v diagnostics only. Its initial caution about an unknown standard angular belief was resolved by the source audit above; its numerical p/v results are unaffected. It supplies no evidence to deploy an extra learned gate.

The later prospective TT137 application has a distinct preassigned gate (`artifacts/tt137_forward_plasticity/protocol.json`): the independent confirmation24 must beat stock113 returns, the whole32 must beat140, and exact matched first-offer rescues in those24 must at least offset matched first-offer losses. The initial8 continuation rule and this later application gate serve different purposes. No application games start before completed32 and native installation parity.

Native scoped-installer equality is complete: the same changed positive game reproduces disabled stock1/215commands and enabled3/392commands exactly, including all centers and selected beliefs in enabled mode. Full32 sensor qualification nevertheless failed the prospective application gate.
