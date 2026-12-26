# CL1614 · What transferred to the new actuator?

[Protocol](PROTOCOL.md) · [Study](../../scripts/continual/transfer_filter.py) · [Scores and trajectories](results.json.gz) · [Tests](../../tests/test_transfer_filter.py) · [Memory duration](../cl1615_recent_motion/README.md)

**Updating the model of the arm improved powered hits under every response change. The advantage of starting with the table prior depended on which motor used it.** On the capped motor, updating regained 38 hits over fixed and 14 over resetting between drops. A generic adaptive model finished three short of the table prior. On the newer feedback motor, generic won by three. Both actors already practiced bouncing.

Use CL1557's 24 offers twice with the same initial histories under two contact laws. Repeat each six-offer setup under three pitch response changes. Desk uses the [CL1271](../cl1271_response_shape/README.md) step response fitted on public recordings 41–50. Delay shifts its onset by a 30 Hz interval. Rotate reassigns the normalized responses cyclically. Preserve final gains. Both stresses are artificial. The simulated encoder stream follows each player's own commands. Optical inputs, other joints, Ready and activation windows are archived. There are four setups and 24 distinct releases, repeated for paired comparisons. These are development results.

Each cell below is the total number of consecutive powered hits starting at the second contact. One contact must be before the deadline with paddle speed above 50 mm/s upward and a subsequent rise of at least 45 mm. Qualification continues until the first failure.

| Initial model and updates | Capped Desk / delay / rotate | Feedback Desk / delay / rotate |
|---|---:|---:|
| Broad table, carry | 43 / 21 / 41 | 41 / 20 / 41 |
| Same, frozen | 30 / 11 / 26 | 29 / 11 / 25 |
| Same, reset per attempt | 38 / 16 / 37 | 37 / 13 / 35 |
| Narrow table | 39 / 18 / 36 | 39 / 17 / 35 |
| Generic | 42 / 21 / 39 | 42 / 21 / 42 |
| Table mean, generic covariance | 43 / 21 / 40 | 41 / 21 / 41 |
| Generic mean, table covariance | 42 / 20 / 40 | 41 / 20 / 40 |
| Table joint blocks reassigned | 44 / 20 / 39 | 41 / 20 / 41 |
| Broad with ten real examples | 43 / 16 / 33 | 42 / 16 / 30 |
| Choose broad carry or new observer | 43 / 21 / 41 | 41 / 20 / 41 |

Capped carry beat each individual required comparator on at least two arms. The pooled win survived omitting any setup for each comparison, including the small margins over generic and reassigned. It beat all controls simultaneously only on rotate. Feedback carry lost to generic on all three and tied reassigned. Real examples used the same histories as the Desk fit and cost hits on both other responses. The optional selector compared clipped errors before updates from the same movements. It kept the existing posterior on all 264 activations, including ties at first exposure. No evidence for switching or a generally superior source.

The capped model scored 8 / 3 / 8 total hits over the eight first offers per response. Of its net 14 over reset, 16 changed from zero to one, one from one to two and three from two to one. Feedback gained 18 new singles and lost one pair. Capped rapid measured turns rose 30 to 41 and feedback 29 to 43. The worst 500 ms travel after stopping fell 3.77 to 3.38° and 3.84 to 3.60°. Under delay, the capped actor had two pairs with carry versus four with reset. The [matched duration comparison](../cl1615_recent_motion/README.md) tests whether any older history was necessary.

## Recorded prediction and retention

On Desk 51–58 the broad prior had .1121° mean absolute prediction error over the first five changes per drop and .0932° overall. Fixed scored .1528 / .1181°, reset .1508 / .1046°, generic .1015 / .0916° and table mean with generic covariance .0983 / .0913°. After ten earlier recordings, overall errors for broad and generic were .0869 and .0857°. Scores use recorded pitch changes before each update. Recorded prediction does not measure physical play.

On 1,366 independent archived CL710 table-command intervals reissued through the CL952 response family, the initial broad prediction error was .02231°. After each six-offer sequence, mean error for the capped working observer rose to .03852 / .05282 / .03533°. Feedback gave .03833 / .05251 / .03527°. A separate original copy trivially retains the initial prediction. This is interference in the fitted arm response. Recovering the appropriate memory at a skill change and retaining actual play remain unverified.

Run `python -m scripts.continual.transfer_filter` with output absent and the public recorded Git object present. CPU 16.06 seconds.
