# Re-score the same commanded options without changing the nominal proposal list

TT134 diagnosed two real misses that the original public native model called legal. Its later dense vertical fit was closer to the actual ball, but re-running proposal generation under that fit lost a paying candidate. TT75 and TT141 checked a single recorded action or changed the planner's initial flight state. TT146 makes a narrower test. Could an extra current camera belief pick a better existing motor option without changing the original candidate set or displacing an unsupported singleton?

The screen reuses six actually adjudicated physical windows. Two have the older TT129 false-legal signed rates. Two have the genuine TT134 paying signed rates on changed physical arrivals. Two have a paid and missed motion from identical far strikes, near bounces and preceding controls on 3431 and 5530. These last two known paid/missed pairs are separate archived witnesses, **not** necessarily two polished options already admitted by a particular ordinary planner. [Locked cases, source hashes and eight exact candidate rate hashes](protocol.json)

The original 30 Hz reconstruction and encoder-initialized body remain the nominal model. The primary extra model uses only public dense height and vertical velocity at the same clock, retaining original horizontal state, bounce and spin. It inherits the TT134 sanity bounds and requires agreeing public phase. Full dense position/velocity and the fixed TT141 horizontal mix are descriptive, correlated alternatives, not extra independent votes. Both also retain original spin to isolate the position/velocity change. Missing or incompatible estimates abstain. All test evaluations use the same recorded signed rates up to 26 controls, then the same zero-rate hold and native evaluator through 77 ticks. Each belief includes the original deterministic paired optical perturbations. The candidate commands are not re-generated, re-timed or optimistically refitted. [Causal beliefs, actuator/radius/landing verdicts and exact prefix receipts](verification.json.gz)

The gate can replace the original score-ranked legal candidate only when the primary extra belief and both of its perturbations reject it, and an existing nominally legal alternate retains at least the original jitter support and earns a current primary return with additional perturbation support. A singleton or missing alternative never changes. The original proposal, optical estimates and actions never depend on the adjudicated actual result. This is a private prediction comparison, not a new score or proof that its heuristic jitter states are independent sensors.

## What changed under the extra belief

Each cell shows the central legal result followed by the number of legal outcomes under the two fixed perturbations. For paired cases the order is physical miss, then paid return.

| Actual case | Legacy | Primary z/vz | Full p/v | Fixed horizontal |
|---|---|---|---|---|
| Older 6500 miss | legal, 1 | no causal fit | no causal fit | no causal fit |
| Older 7776 miss | legal, 2 | illegal, 2 | incompatible | incompatible |
| Changed 6500 pay | legal, 2 | legal, 2 | legal, 2 | legal, 2 |
| Changed 7776 pay | legal, 2 | legal, 2 | legal, 2 | legal, 2 |
| 3431 miss/pay | legal, 1 / illegal, 1 | illegal, 1 / illegal, 1 | illegal, 1 / illegal, 1 | illegal, 1 / legal, 1 |
| 5530 miss/pay | illegal, 1 / legal, 1 | legal, 2 / legal, 2 | illegal, 0 / legal, 1 | illegal, 0 / legal, 1 |

Both TT134 paths stayed legal with full perturbation support. The changed 6500 path's modeled contact radius nevertheless grew from 34.9 to 64.1 mm, whereas the actual contact was 53.9 mm. Applying the corrected-model 55 mm interior cutoff as a new veto would have dropped a true return even with its commanded path held fixed. On the original 7776 the vertical model rejected the miss at the central estimate but not at either nearby hypothesis. On 5530 the original already favored the real pay. The primary vertical correction alone made it harder to distinguish from the real miss.

The fixed horizontal hypothesis on 3431 was informative. It correctly separated the archived miss and pay without changing either motion, predicting outgoing vertical velocities −0.936 and +2.639 m/s versus actual −0.887 and +2.932 m/s. But legacy labeled the paying path illegal. That is an example of **nominal shortlist admission** limiting a secondary verifier, not a protected reranking win. A later study could examine archived candidates rejected before final ranking without immediately allowing them to override a paying incumbent. One descriptive case does not qualify that policy.

The sealed gate preserved both known TT134 paying paths but corrected neither paired choice, so **no live actor was changed and no new game was run**. The screen used 581 exact physical prefix controls, 81 fixed-rate private trajectories and 28.08 CPU seconds in six cases, excluding native-kernel compilation. Four uncached prefixes produced 844 valid stereo pairs from 850 actual crop captures. The two TT134 cases reused their already measured same-clock dense snapshot.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt146_ensemble_verifier seal
python -m scripts.experimental.tt146_ensemble_verifier run
python -m pytest -q tests/test_tt146_ensemble_verifier.py
```
