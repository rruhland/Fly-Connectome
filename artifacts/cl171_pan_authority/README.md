# CL171 · Why the faster sweep barely changed impact speed

[Plan](PROTOCOL.md) · [Native instrumentation](../../scripts/continual/pan_authority.py) · [Flight and motor analysis](../../scripts/continual/pan_authority_score.py) · [Results](results.json)

The pan motor was at its available drive torque on 27/28 original contacts and all 28 at the faster rate. The commanded reference increased from 2.52 to 3.24 rad/s. **Actual speed at impact stayed close to 2.78 rad/s**, about half of unloaded speed. The actuator already used its available torque to chase the moving reference. More commanded speed largely widened the tracking gap. No contact was within 10% of unloaded speed. These are instantaneous measurements under the current native actuator envelope. They do not establish a global motor speed limit.

| Physical measurement at impact | Practice 17 | Separate 11 |
|---|---:|---:|
| Original / faster median speed, rad/s | 2.772 / 2.776 | 2.776 / 2.798 |
| Median paired speed change, rad/s | .004 | .000 |
| Identical speeds | 5 | 5 |
| Median tracking lag, rad | .087 → .186 | .106 → .145 |
| Median change in forward surface speed, m/s | .046 | .020 |
| Median timing relative to scheduled contact, controls | −.22 | −.59 |

No reference was stopped at contact. The contact step ended within one control of the forecast in 26/28 cases. The higher command made little difference despite being in effect on every contact.

## What velocity would have been enough?

The free-flight check agreed with 26/28 native outcomes, at the predeclared minimum. Both errors predicted short on an actual win. Dropping spin gave 25/28. The model integrates unconstrained ball flight through net height and toward the table, ignoring any net collision and deflection. All 20 forward faults were classified short and two more contacts went backward.

At the actual exit, a forward-only increase somewhere from .3 to 1.2 m/s in .3 steps sufficed in projection for seven of ten forward faults in each archive. The same count held if changing vertical speed alone. Joint changes had at least one solution for each forward fault. Aiming laterally toward mid-depth or varying drag by 10% kept the forward-only counts unchanged. Treat these as per-input possibilities. No single movement has delivered these changes. Test another source of velocity, guarding against loss of reach and aim.

The diagnostic hook records pan state before the solver step, drive force and limits on that step, then world spin at separation. It uses earlier rows of an evaluator-only trace. It reproduced the approach, pre-contact observables, exit and nominal legality of both archived commands exactly. Native and projection cost 8.69 CPU seconds excluding imports and grading setup. Run the pan_authority and pan_authority_score modules with PYTHONPATH=.:src and the CL161 environment.
