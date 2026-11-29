# A separate flat +6 cm regulation station

TT127 commissioned this exact flat table-edge installation and obtained answered interior contacts from both physical low donors. Those were development coach results on fixed deliveries. The existing whole-game lateral course in TT68 kept the +12 cm station. TT63 selected +12 cm from its atlas before its live qualification, and TT84 studied a wedge and lateral move. None of those full-game comparisons establishes what +6 cm does with a continuing ordinary learner. [TT127 station and development donors](../tt127_clamp_continuation/README.md) · [TT68 +12 cm course](../tt68_clamp_transfer/README.md) · [TT84 wedge experiment](../tt84_installation_system/README.md)

The new comparison uses the first 12 actual TT187 live cards in their original order. It starts from the same qualified TT180 post48 carry with the same ranker, optical reprojection, controller and immediate legal-reward learning. The mounted condition registers the old motor fields and stored lookup keys by subtracting .06 m from x only. Encoders and references are not shifted or zeroed. Geometry, live camera p/v, physics, contact planning and opponent operate in the original world frame. The surveyed ready is the existing TT127 pose, about 1.12 mm from the original world blade center. Only the existing near clamp and base have new root positions. This is a changed native simulation station, not a result on the stock centered fixture and not a claim about manipulation of a physical robot. [Exact assembly and camera/mechanics invariants](installation.json) · [Full paired design and serial/source digests](protocol.json)

The first complete archived centered game must reproduce all actions, searches, native referee events, placements, score, motor audit and learning digests before the mount plays. Independent CAD replay is required for opposed same-arrival opening outcomes, any qualifying low/long evidence, and the mounted peak. The conditional next 12 cards are fixed, not drawn after seeing results. Scope and hard criteria are in the protocol. No unfinished benchmark is stopped or changed to make room. [Existing worker completion](launch-window.json)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
nice -n 6 python -m scripts.experimental.tt197_flat_six_learning seal
nice -n 6 python -m scripts.experimental.tt197_flat_six_learning survey
nice -n 6 python -u -m scripts.experimental.tt197_flat_six_learning parity
nice -n 6 python -u -m scripts.experimental.tt197_flat_six_learning run
nice -n 6 python -u -m scripts.experimental.tt197_flat_six_learning audit
# Only if all recorded prerequisites pass.
nice -n 6 python -u -m scripts.experimental.tt197_flat_six_learning extend
```
