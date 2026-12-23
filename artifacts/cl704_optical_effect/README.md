# CL704 · More lift on the second hit crowded out the fourth

[Protocol](PROTOCOL.md) · [Study](../../scripts/continual/optical_effect.cjs) · [Evidence](results.json) · [Causal motion model](../cl703_causal_impact/README.md)

**Reject the learned scalar effort correction.** Doubling the original request increased successful pairs from 22 to 29, while four consecutive active contacts fell from 10 to 4. Fitting the effort from visible outcomes also produced just four four-hit runs. Keep the original policy for comparison. Only the position cue added to the fixed reciprocal response passed its narrow centering test. It still lost later hits.

| Method | Two | Three | Four | Height error, cm | Center error, mm | Off face |
|---|---:|---:|---:|---:|---:|---:|
| CL703 | 22 | 18 | 10 | 8.78 | 33.3 | 30 |
| Double effort | 29 | 14 | 4 | 8.32 | 39.6 | 32 |
| Reciprocal | 21 | 13 | 5 | 8.14 | 35.6 | 32 |
| Update reciprocal | 25 | 13 | 4 | 8.45 | 38.6 | 32 |
| Center | 21 | 11 | 4 | 8.64 | 22.5 | 29 |
| Update and center | 23 | 9 | 4 | 8.25 | 30.5 | 30 |
| Reciprocal and center | 19 | 11 | 2 | 7.86 | 27.9 | 29 |

Each method faced the same eight new release patterns on four synthetic bodies. Both lateral velocity signs occurred on each axis, though six of eight x velocities were negative and six y velocities positive. Every calculation includes all offers. Errors refer to encounters two to four. Missing hits count as zero height and 76 mm radial error. Counts require consecutive active contacts from the first. Timings in the evidence are in nominal 30 Hz exchanges from release for first changed writes, 60 Hz ticks from the start of waiting for optical updates, and milliseconds from release for contacts.

## Why a stronger response failed

The CL703 axial request is tied to the first optical approach. The synthetic face averaged only 46, 42, 61 and 49 mm/s upward on contacts one through four here. Under the simplifying assumption of vertical motion and equal impact heights, maintaining a 16 cm rise would have needed roughly 195 mm/s on the previous CL703 releases. That is a diagnostic using environment restitution. The learner never sees that value.

With the new fit, second-contact face speed reached 108 mm/s on average, but the fourth fell to 28 mm/s among reached contacts. On that fourth contact the mean y component of the face normal was −0.080 vs −0.050 on the original. At Ready, lifting with all three pitch joints rotates the face in the same direction. Substantial normal speed and precise tilt must coincide. A stronger request also leaves less room for delayed recovery before the next flight. Missing contacts affect these descriptive speed and tilt means. Do not rank by them.

The position cue alone reduced radial error from 33 to 22 mm but cost seven triples. Added to the fixed reciprocal fit it reduced radial error by 22%, at the allowed loss of two triples. None of these methods outperformed the original on the four-hit objective.

## What changed

* Preserve CL703's joint timing and per-offer CL694 initialization. No new bounce experience at entry. Supply the public height and initial center. The same two registered views and hand-point assistance remain.
* Start with [CL448](../cl448_table_snapshot/README.md)'s archived axial coefficient from [reciprocal.fit](../../scripts/continual/reciprocal.py). Its input is the relative incoming velocity in the frame moving at the average of incoming and outgoing velocity. At a new optically inferred flight, use the next approach speed as a proxy for the preceding departure. Update one scalar using the preceding requested effort as label. This conflates tool response, incoming speed errors and object properties. The initial request stays the same until a new flight is observed. No command uses contact truth.
* Estimate the target speed and time scale from the public height and the acceleration intercept of the table optical fit. Feed the projected horizontal arrival error divided by that time scale to the existing velocity cue. No added trajectory planner. This is an assisted goal transformation.
* The reference [OpenArm juggling law](https://github.com/chouhananand/table-tennis-robot-sim/blob/main/tt/juggle_law.py) uses impact speed and horizontal correction over the next flight. Its [comparison](https://github.com/chouhananand/table-tennis-robot-sim/blob/main/results/replication_table.md) distinguishes high-rate simulated position tracking and the experimental systems of Nakashima et al. and Ji et al. Here the vision, motor history and delayed 30 Hz joint budget are materially different. The optical proxy also differs from the [real branch's earlier gain adjustment](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_goal.py).

## Next contrast

The learner can go to zero requested increment between perceived encounters while the previous target and the physical motion persist. Compare retaining the last request to continuing to query the table motor for equilibrium. Test for reduced face bias without losing the opening. Keep goal conditioning, delay knowledge, movement bounds and outcome learning separate.

```sh
node scripts/continual/optical_effect.cjs | diff - artifacts/cl704_optical_effect/results.json
```

Full V8 reconstruction matched the cached donor. CL703's historical scores reproduced after adding optional optical and evaluation hooks. New checks covered first-flight identity, update timing and centering sign. No native, real-time or physical evidence. No access to live launchers, hardware or private records. Independent energy and direction reviews by energy_direction and lateral_check.
