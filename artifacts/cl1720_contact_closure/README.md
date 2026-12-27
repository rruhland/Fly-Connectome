# CL1720 · What determines the next sideways departure?

**Use the relative motion at both contacts when learning how a joint movement affects drift.** In these simulated lively releases the first impact removed tangential slip. That left much of the effect of spin encoded in the first outgoing velocity. The pitch change of the moving paddle mattered more for predicting the next departure than the difference between .78 and .80 restitution. Matching the ideal correction required substantial motion. Keep the existing player.

[Protocol](PROTOCOL.md) · [Simulator check](../../scripts/continual/contact_closure.py) · [Results](results.json.gz) · [Encoder comparison](ENCODERS.md) · [Analysis](../../scripts/continual/contact_closure_encoders.py) · [Records](encoders.json) · [Tests](../../tests/test_contact_closure.py)

Use [CL1714](../cl1714_repeat_cause/README.md)'s twelve lively CL1693 films on their original arms and with four [CL1710](../cl1710_delay_readout/PROTOCOL.md) actuator assignments each. These are repeated films. Reissue all five joints for the original prior and signed readouts. Keep the same optics history, next commands and stop. Both readouts reproduce all 45 mm, 50 mm and ±10 ms minimum scores. Check all original prior impacts within 10⁻⁷ SI and the available second outgoing y labels within 10⁻¹² m/s. The world y direction runs along the nominal handle. Physical contact two is the first possible powered lift.

## How an unknown spin enters

For ball radius R, normal n, outgoing velocity v and local paddle material velocity S, zero relative tangential slip implies that the transverse part of the new spin is n × (v − S) / R. The component along n remains undetermined. Under the simulated shell inertia the tangential impulse cancels slip until the friction cap binds. There is no spin decay during free flight. The change of normal between contacts is small enough here that simply omitting the unknown axial component is accurate.

On the 48 changed-arm prior reissues, 46 reached contact two and 44 earned the first power. The largest ratios of requested tangential impulse to friction cap on the 46 were 19.6% at contact one and 12.5% at two. The simulator therefore always stuck during these impacts. Initial spin still affects the first departure and its position on return.

For near-level contacts a scalar approximation uses the following terms in SI. Subscripts 1 and 2 denote the two impacts, e is restitution, L is upward lift at the contact patch and v⁻ and v⁺ are incoming and outgoing ball velocities. Apply the factor .4 from the tangential impulse to the difference in surface velocity and the contribution inherited from contact one.

    v⁺₂y ≈ v⁻₂y + (.6 + e)(L₂ − v⁻₂z)n₂y
                 − .4(v⁺₁z − S₁z)n₁y + .4(S₂y − S₁y)

The inputs here are simulated mechanics, including contact times and velocities. This checks what must be estimated. No measured-camera prediction claim follows.

| Estimate of second outgoing y | Mean absolute error on 46, mm/s |
|---|---:|
| Carry incoming y | 77.60 |
| Add only the normal impulse | 35.81 |
| Set incoming spin at contact two to zero | 38.55 |
| Recover transverse spin, then apply full impulse | 0.10 |
| Scalar approximation | 0.31 |
| Scalar with fixed e = .79 | 0.63 |
| Reuse contact one's normal at two | 45.49 |
| Ignore change in y surface speed | 21.37 |
| Assume a level first contact | 12.85 |

Original-arm prior scalar error was .24 mm/s over twelve. Changed-arm signed error was .40 over 46. On the prior with friction reduced from .13–.26 to .02 from the start, all 48 reached contact two, 20 first and ten second tangential impulses saturated. Transverse reconstruction error rose to 14.03 mm/s, scalar error to 16.12, worst 62.66. This challenge changes the initial departure and sample membership. Friction and sticking on the real paddle are unknown.

## Change the impulse while holding lift fixed

As a diagnostic, cancel the predicted y velocity at impact two. Either rotate the effective normal and local material velocity by the negative scalar prediction divided by (.6 + e)(L₂ − v⁻₂z) radians, or alter tangential surface speed by the negative prediction divided by .4. Recompute the impulse, including spin and friction. Preserve the actual contact position, time and normal lift. Keep the face geometry and all following motion unchanged. These impulses use simulated information, and a physical joint action would also alter interception. Apply the same nominal correction under ±10 ms timing shifts, zero for a missing nominal second contact.

| Player and changed-arm diagnostic | Powers | Reached 1 / 2 / 3 / 4 | 50 mm | Sum of timing minima |
|---|---:|---:|---:|---:|
| Prior | 67 | 44 / 22 / 1 / 0 | 67 | 61 |
| Prior, rotate normal | 90 | 44 / 41 / 5 / 0 | 90 | 80 |
| Prior, change surface speed | 89 | 44 / 41 / 4 / 0 | 89 | 81 |
| Signed | 65 | 46 / 18 / 1 / 0 | 65 | 59 |
| Signed, rotate normal | 95 | 46 / 42 / 7 / 0 | 95 | 87 |
| Signed, change surface speed | 91 | 46 / 41 / 4 / 0 | 91 | 83 |

Consecutive powers from contact two require speed >50 mm/s, rise ≥45 mm and impact before expiry. No nominal powers were displaced. Prior rotation gained 4 / 6 / 6 / 7 by camera group. Under timing minima it gained 21 and displaced two. No other intervention displaced timing minima. Both original-arm readouts rose from 18 to 24 powers with either intervention.

Among the 19 prior pair opportunities from [CL1714](../cl1714_repeat_cause/README.md), both interventions secured all 19. Median absolute rotation required for **full cancellation** was 4.61° and ranged from 3.45 to 8.31°. The alternative median surface-speed change was 501 mm/s. For scale, the median observed change in the y component of the normal corresponded to about 1.31° near level, and that of surface speed was 55 mm/s. Rotating the impulse increased median second rise by 2.36 mm in this subset. Merely landing within the paddle can require a smaller change than cancellation. Neither the necessary physical control nor sustained play was demonstrated.

## Can encoders identify a movement's effect?

Exploratory after seeing the mechanics. On matched releases and actuators, estimate the **change** of second outgoing y from prior to signed. Use quantized pitch encoders bracketing each public deadline, including the following read. The original-arm prior encoder histories reproduced every archived pitch reading over the reissued interval. Use the generic rigid kinematics around Ready, fixed .79 and nominal speeds, ignoring any change in first ball departure. For each readout with q in radians and rate in rad/s, use the following approximate movement term in m/s, then subtract the two terms.

    2.2935 sum(q₂) − .6 sum(q₁) + .4 J · (rate₂ − rate₁)
    J ≈ (.233, .119, .004) m/rad for shoulder, elbow and wrist pitch

Public estimates came from activation and first revision on the fixed films. Their absolute timing errors averaged 13.5 and 22.1 ms against the changed-arm contacts. Of the 48 paired reissues, 46 had both second contacts and both estimates.

| Mean absolute error of the change, mm/s | Predict zero | Angle | Surface speed | Both | Swap shoulder and wrist speed coefficients |
|---|---:|---:|---:|---:|---:|
| Public deadlines | 27.42 | 16.47 | 26.81 | 12.10 | 12.55 |
| True contact times | 27.42 | 11.67 | 26.49 | 5.23 | 5.87 |
| Public, 41 identical first departures | 25.95 | 16.13 | 23.47 | 12.87 | 12.60 |
| Public, original 12 arms | 6.86 | 7.85 | 10.87 | 5.07 | 5.46 |

At public deadlines both terms together agreed on 41/46 signs and improved over zero in three camera groups. Group three averaged 17.35 vs 17.25 mm/s. Swapping the rate coefficients also agreed on 41 signs. The evidence is too weak for joint-specific credit. These estimates are retrospective, and optical cues stayed fixed under changed movement. A useful next check would predict the change before acting and test whether a smaller attainable correction preserves first lifts with regenerated images.

From a disposable checkout without the two generated result files, run the following with one numerical thread. CPU including child processes was 1.81 + 1.95 = 3.76 seconds, excluding inspections and tests. Rerunning changes dependent hashes. Three tests passed.

```sh
.venv/bin/python -m scripts.continual.contact_closure
.venv/bin/python -m scripts.continual.contact_closure_encoders
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_contact_closure.py
```
