# CL756 · Bounded command increments in the joint response

**Hypothesis.** The CL739 linear regression can rely on more lift per command than the eight-count limit permits. This can cause a downward change now to cancel the pitch attributed to excessive lift later. Accounting for the bound inside the regression should advance useful upward motion, particularly for the second and third approaches under flexible response. It may also saturate more commands or trade away orientation, travel and recovery. Check these costs.

Keep the CL749 centered motor, including its cue times, angle request, effort, opening prior, permission, command quantization, position bounds and three independent encoder response updates. Replace only the conditional increment calculation. Use the same two outcomes and pending movement as CL739. Let each column `c` be the contribution of an independent unit change to pitch and vertical speed, computed from the current learned impulse weights. Use the CL739 ridge `R = diag(.35², .016²)` and the actual write bound `L = 8 × 360 / 4096` degrees. Match moments with the following two scalar unknowns.

```
d = requested outcomes − pending outcomes
m(z) = L tanh(z / L)
R λ + Σ c m(cᵀλ) = d
```

This is the scaled mean under exponential tilting of symmetric two-point increments with support ±L. Its slope at zero is one, matching the linear readout locally. Solve a strictly convex two-variable equation using damped Newton steps. Return only the three current means. No forecast change, stroke, action sequence, simulation rollout or setup identifier enters this calculation. Absolute reference limits still act on the final write. The model does not enforce cumulative travel in its moments. CL741 limited the aggregate speed request and decayed late writes. Here the bound enters separately for every response coefficient, with no persistence or decay rule.

Compare the same centered readout with unbounded CL739 moments to isolate the motor change. Compare bounded online with the identical bounded readout freezing encoder learning and rotating measured axes to break their association with commands. All arms keep upstream flight learning. Reset on each release. Distinguish any effect of these within-drop updates from transfer or memory across attempts.

On saved observations inspect how a single read differs at identical prefixes. Measure lift-direction changes under high demand before contacts two and three. This is a mechanism check only. For behavior count all offers, active second hits, consecutive second and third hits, runs through fourth, gained and displaced wins by blade, longer runs, speed, travel, reversals, jerk and return near Ready. A benefit confined to one release, or reproduced by the matched learning controls, is insufficient evidence for online learning. Use distinct stress schedules for single and repeated settling. This simulation cannot establish physical readiness.

### Roster and stop rule

Reuse the eight CL755 starts, both blades, assigned cameras, actuators and signed repeated perturbation, same two seconds. Reuse CL755 center and drift records. Run bounded with online, frozen and broken Joint response under exactly those conditions. Primary screen against center requires at least three additional pairs, positive after excluding any one release, gain under flex, at most one pair loss, at least one net gain through fourth. Require net pair gain vs drift, no unauthorized writes, and median reversals per moving second and jerk per speed within 10% of center. For within-drop learning require at least two more pairs and a gain through fourth vs each of frozen and broken, surviving removal of any one seed on pairs. Run matching single disturbance and new starts only if the behavioral and movement screens pass. No fitting or follow-on variants if negative.
