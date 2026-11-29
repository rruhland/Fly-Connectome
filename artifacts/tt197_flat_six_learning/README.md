# A separate flat +6 cm regulation station

TT127 commissioned this exact flat table-edge installation and obtained answered interior contacts from both physical low donors. Those were development coach results on fixed deliveries. The existing whole-game lateral course in TT68 kept the +12 cm station. TT63 selected +12 cm from its atlas before its live qualification, and TT84 studied a wedge and lateral move. None of those full-game comparisons establishes what +6 cm does with a continuing ordinary learner. [TT127 station and development donors](../tt127_clamp_continuation/README.md) · [TT68 +12 cm course](../tt68_clamp_transfer/README.md) · [TT84 wedge experiment](../tt84_installation_system/README.md)

The new comparison uses the first 12 actual TT187 live cards in their original order. It starts from the same qualified TT180 post48 carry with the same ranker, optical reprojection, controller and immediate legal-reward learning. The mounted condition registers the old motor fields and stored lookup keys by subtracting .06 m from x only. Encoders and references are not shifted or zeroed. Geometry, live camera p/v, physics, contact planning and opponent operate in the original world frame. The surveyed ready is the existing TT127 pose, about 1.12 mm from the original world blade center. Only the existing near clamp and base have new root positions. This is a changed native simulation station, not a result on the stock centered fixture and not a claim about manipulation of a physical robot. [Exact assembly and camera/mechanics invariants](installation.json) · [Full paired design and serial/source digests](protocol.json)

The first complete archived centered game must reproduce all actions, searches, native referee events, placements, score, motor audit and learning digests before the mount plays. Independent CAD replay is required for opposed same-arrival opening outcomes, any qualifying low/long evidence, and the mounted peak. The conditional next 12 cards are fixed, not drawn after seeing results. Scope and hard criteria are in the protocol. No unfinished benchmark is stopped or changed to make room. [Existing worker completion](launch-window.json)

## First 12 complete. No continuation

The centered camera path reproduced release 12644 bit-for-bit, including 982 issued controls, every search, 9 own and 10 far legal returns, the court events and the earned motor memory. TT120's exact continuation was active. After that check, all 12 mounted points ran once and ended by the ordinary referee. On 4788, an identical-timestamp net separation is recorded after the valid own-half terminal event. The original last-event counter reports 11, but the adjudicated count is 12. [Exact centered parity](centered-parity.json) · [Verified terminal and extension decision](termination-and-gate.json)

| Same 12 natural starts | Centered TT187 | Flat +6 cm |
| --- | ---: | ---: |
| Own / far legal returns | 61 / 73 | 79 / 91 |
| Median / zero scores | 3 / 2 | 2 / 5 |
| At least 5 / at least 15 / longest | 4 / 1 / 22 | 4 / 3 / 27 |
| Common-plane ordinary paid, h ≥ 1.047 m | 35 / 35 | 48 / 48 |
| Common-plane transition paid, 1.00 ≤ h < 1.047 m | 25 / 33 | 30 / 38 |
| Common-plane low paid and answered, h < 1.00 m | 1 / 5 | 1 / 5 |
| Native simulated seconds | 117.47 | 147.74 |
| Player loop CPU seconds | 176.43 | 205.24 |
| CPU ms per issued control | 25.01 | 23.14 |

The common world receiving line is y = −1.10 m, with the same projection to the deep receiving height in both conditions. Every legal incoming in these points reached that common line. Once returns differ, the subsequent reply distribution changes, so only the opening comparisons are individually matched. The mounted loop took 353.14 seconds of wall time on the shared host. The old centered control logs CPU but not separate wall time. [Complete physical tapes and costs](mounted.json.gz) · [Paired comparison and common-plane coverage](comparison.json)

All 12 openings matched down to far contact, near bounce, receiving-line position and velocity. There were no opening rescues. The mount lost the stock successes on 9117 and 4788 at transition heights and on low 12403. It preserved the ordinary shelf, scored one later low and produced three longer points at or above 15 after an already-paid return. Those gains did not offset the median decline or demonstrate improved low receiving. The preassigned continuation gate therefore failed. No game 13 was played.

Independent replay reproduced both versions of every changed first outcome and the mounted peak. The longest mounted point, 15294, had 27 own and 28 far returns on one launch, compared with four own returns in the centered match. Its 21,511 CAD solver samples showed no penetration and minimum clearance 15.34 mm. All seven required tape replays had zero penetration across 30,823 solver samples. This peak belongs to the separate mount, not the centered benchmark. [Full native replay and CAD evidence](native-witnesses.json) · [Actually carried mounted checkpoint](mounted.npz)

The only mounted low paid and answered was the eighth delivered ball in the 18-return 12644 point. Its projected height was .97486 m and its actual world lateral position at y = −1.10 m was −.22574 m. An independent replay matched the entire referee and placement history, including a 47.32 mm interior contact on the negative face, the legal landing, and the real far paddle reply. All 14,431 extra CAD samples were clear. This proves a low return with the actual mounted camera actor, but it followed a different previous rally and did not rescue a shared first arrival. [Native interior-contact witness](native-low-witness.json)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
nice -n 6 python -m scripts.experimental.tt197_flat_six_learning seal
nice -n 6 python -m scripts.experimental.tt197_flat_six_learning survey
nice -n 6 python -u -m scripts.experimental.tt197_flat_six_learning parity
nice -n 6 python -u -m scripts.experimental.tt197_flat_six_learning run
nice -n 6 python -u -m scripts.experimental.tt197_flat_six_learning audit
nice -n 6 python -m scripts.experimental.tt197_flat_six_witness outcomes
nice -n 6 python -u -m scripts.experimental.tt197_flat_six_witness low
# Only if all recorded prerequisites pass.
nice -n 6 python -u -m scripts.experimental.tt197_flat_six_learning extend
```
