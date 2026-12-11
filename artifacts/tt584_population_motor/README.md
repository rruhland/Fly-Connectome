# TT584 online physics population, frozen direct feedback at deployment

TT584 searches the parameters of one continuous camera/encoder-to-joint
feedback field added to literal TT553, not a choice among cue-triggered motion
tapes. The six-stage course authorizes simulator-paired optimization on native
points. It is not single-stream online adaptation, and the resulting policy
does not learn or generate proposals while being evaluated.

The incumbent's own present command remains the base. For each currently
observed incoming ball, relative ball position, relative and absolute
velocities, and present joint servo error feed 32 coefficients organized
over four signed joint directions. A smooth visible y/vy envelope lets the
same law contribute throughout the approach, beginning with the opening
receive. Missing evidence leaves the original command alone. The final
command is bounded by the existing actuator rails. Its measured difference
from TT553’s same-state command is preserved per native point. No future
frame, path, plan, near-side simulation, point number, score, or opponent
width is used as a policy input.

The four directions are an equal-release SVD of actual successful physical
TT573 signed changes, not teacher commands or counterfactual scores.
Fifteen distinct rescued roots contributed and the first four directions
account for 88.7% of the attained change energy. A ridge fit to these
physically issued changes supplies just the first exploration direction.
Training starts with all weights zero. TT553's four-return 10932 replay
checks the literal incumbent and ROI on an independently rerun previously
recorded game, matching its serve, native actions, events and placements
exactly.

Four antithetic pairs are ranked each generation, then a normalized weighted
difference of the top three pairs is physically tested as an additional
candidate. Practice rolls are actual whole points carried through own point
wins and unplayed serves. No reward clipping ends the physics early. The
training objective puts substantially more weight on turning zeros into
paid openings and attaining a second/third legal return than extending a
jackpot. Compact and lateral score separately, with the weaker width given
additional weight. Earlier paid streams contribute an explicit retention
cost, and one previously payable confirmation opening loss prevents
adoption. The best main-panel change is replayed on two additional unfamiliar
starting draws and two other earlier paid streams before adoption. The next
generation searches about the exact accepted child when there is one.

TT562 tested a single bank of eight signed laws with a .057 nominal residual
cap, protected openings from any intervention, and took no fitted population
step. TT584 iterates genuine whole-play parameter updates, allows openings,
and records the attained action difference after the rails rather than
assuming the requested dose. October Pong found a useful scale near .095
function RMS and positive early adaptation across repeated enacted child
updates, but did not establish broad older-skill retention. This motivates
measuring both dose and whole older continuations rather than extrapolating from a
training score. The population update is a bounded, physically verified
variant of [ARS](https://arxiv.org/abs/1803.07055).

## Replay and artifacts

- `protocol.json` seals 48 newly assigned native course starts, 24 new final
  starts, 12 older retained skill tests, complete continuation schedules,
  stage split and input evidence hashes.
- `motor-basis.json` stores fixed public calibration fields and the source
  traces of the actually attained training directions.
- `parity.json` and `parity-00-zero.json.gz` preserve the pre-population native
  parity check.
- `gNN-*.json.gz` contains full physical tape(s); `generation-NN.json` holds
  every signed score, the actually fitted and tried child, and adoption.
  Completed tapes and finalized generations can be resumed without replaying.
- If an actual nonzero child is adopted, `endpoint.json` pins the final
  motor coefficients before the final 24 and old 12 are opened. The exam is
  paired with the original TT553 from the same measured starts and streams,
  not added to the training objective.

Run with the repository venv and the usual EGL, OMP, and BLAS settings:

```sh
python -m scripts.experimental.tt584_population_course seal
python -m scripts.experimental.tt584_population_course run --cores 0 2 3 4
```
