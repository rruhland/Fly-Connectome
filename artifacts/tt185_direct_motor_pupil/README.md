# Can the arm cheaply imitate its own joint commands from recent observations?

A fixed recurrent network with 192 units read the ordinary stereo ball estimate, encoder angles and their one-step changes, the difference from the issued joint reference, and the last actual command. Only its linear output weights were fitted. The network had no native ball state, contact clock, task-specific stroke templates or backpropagation. It learned from 5,055 inbound control steps on 298 physically played approaches across the first 24 source releases. Of those approaches, 252 earned a legal return. One readout used all attempts and another used successful ones. Both ordinary and high-rate source players contributed actions while the pupil always read the ordinary optical features. [Assignment](protocol.json) · [Implementation](../../scripts/experimental/tt185_direct_motor_pupil.py)

On the eight reserved releases the four-control displacement error was lowest when predicting that the most recent command would continue. Errors below are RMS differences in mean normalized joint rate over four successive observed control steps, averaged by approach. Each predictor received the actual observed history at each step. The benchmark tests motion reconstruction and cannot establish the score of deploying any method as a feedback controller.

| Held approaches with a complete four-tick window | Previous issued command | Affine fit | Recurrent, all attempts | Recurrent, successful attempts |
|---|---:|---:|---:|---:|
| 36 physically paid | .155 | .192 | .183 | .185 |
| 14 missed | .131 | .167 | .153 | .159 |

Neither recurrent readout beat the previous-command baseline on any release with eligible paid motion. It improved on the affine fit while losing to an input already available in the servo. The paid-only and all-attempt readouts also used different amounts of training data. Neither reached the gate for physical deployment. [Held per-release results](screen.json) · [Learned readouts](motor.npz)
