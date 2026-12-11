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

## Completed result

The accepted parameter moves were generation 2's 3+, generation 3's 1+,
generation 4's 0− and generation 5's 3+. The first ARS-combined child improved
the six main routine median from 6 to 10.5, but shortened all four confirmation
games and was rejected. None of the fitted ARS combinations was adopted. The
four accepted signs instead became the exact centers of the remaining search.
This produced an actually iterated policy, not evidence that the fitted
ARS gradient generalized. The practice used 516 newly played complete streaks
and 2,854 point CPU seconds, with 14m36s across six generations and 16m23s
including native endpoint assessment. The incumbent was literal TT553.

| Complete physical streaks | TT553 legal / median | TT584 legal / median | TT553 initial paid | TT584 initial paid |
|---|---:|---:|---:|---:|
| 24 new mixed | 115 / 2.5 | 80 / 2 | 21 / 24 | 24 / 24 |
| 12 new compact | 84 / 6.5 | 42 / 2 | 11 / 12 | 12 / 12 |
| 12 new lateral | 31 / 2 | 38 / 2 | 10 / 12 | 12 / 12 |
| 12 older paid skill | 161 / 9 | 40 / 3 | 12 / 12 | 11 / 12 |

Every first measured flight matched its paired incumbent exactly. Three
genuinely failed new opening balls became legal and drew real replies
(10652, 11696 and 12152). No new paid opening was lost. There were 9
longer, 6 tied and 9 shorter whole streaks. New games of at least five
fell from 10 to 6. The longest new uninterrupted physical point fell
from 21 to 13. The 12 older games were 3 longer and 9 shorter, with one
exact paid opener now hitting the net. The full candidate changed
2,060 clocks by at least .025 on fresh games. Joint-normalized applied RMS
was .164 across 2,156 eligible clocks, with .299 peak after the command
rails. Win-carry remained prospective and initial missing feeds did not
count as mistakes.

Independent native replay with articulated CAD, no near actor or camera,
reproduced both routes on new 11696 (0 to 9) and previously paid 3719 (53
to 3). No promotion. The four accepted updates acquired genuine opening
authority, but the same global field was harmful across later ordinary
responses. This is a limitation of this field and training objective,
not a null action or no-learning result. The controller never uses the
native flight details underlying this audit. [Assigned results](results.json)
· [Matched opening audit](matched-openings.json)
· [Independent signed replay](signed-full-witness.json.gz)
