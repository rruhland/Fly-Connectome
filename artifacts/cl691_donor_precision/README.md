# CL691 · Separate the initial action rule from the effect of further learning

[Protocol](PROTOCOL.md) · [Transfer](../../scripts/continual/donor_precision.py) · [Public prefixes](../../scripts/continual/donor_prefix.py) · [Prefix evidence](prefix.json) · [Verifier](../../scripts/continual/donor_precision_score.py) · [Native evidence](results.json) · [Tests](../../tests/test_donor_precision.py)

The shared motor estimates a joint command from measured history and a future effect. It projects eight inputs to six when only the intended encoder displacement and velocity are specified. At each horizon let P be the projection. For original statistics G and b the drop uses A = P G Pᵀ and c = A⁻¹ P b. To keep c from one donor but accept G from another, use the latter's G with a synthetic b = G Pᵀ c. This preserves both intended factors. Keep synthetic labels out of the table learner. A further control rescales practice to match the trace of each post-table A. Optics still learns in every crossed condition.

The public replay checked that joint-frozen twins with the same c issued identical bounded commands on the same packets. Switching only the motor learning geometry, including its overall scale, changed no command before first contact for either pooled, success or random donor. With the initial practice motor the first changes were at ticks 24, 24, 44 and 16, compared with contacts near ticks 13–14. In native play every first change matched its prediction and all first rises agreed to four decimals with the initial motor donor. The changed initial motor itself affects the first hit. No evidence of an immediate benefit from the transferred learning geometry.

| What came from eight table games | CL641 history | CL651 history |
|---|---|---|
| Neither, practice | 4 11 3 7 = 25 | 4 11 3 7 = 25 |
| Initial coefficients only | 4 6 5 8 = 23 | 4 13 4 7 = 28 |
| Information matrix only | 4 12 6 5 = 27 | 4 9 6 5 = 24 |
| Trace alone | 4 7 7 4 = 22 | 4 11 6 5 = 26 |
| Both factors | 4 12 6 5 = 27 | 4 13 6 8 = 31 |

The first and final rows and the cold, stationary, frozen and subset controls in the evidence are from [CL683](../cl683_held_transfer/README.md). New arms used the same four releases. Neither component replicated a gain alone. Stop component promotion. Recorded motor p99 reached 6.67 ms during simulation. Full loop timing is separate.

With the same private simulated wrist profile run `python -m scripts.continual.donor_prefix`, `python -m scripts.continual.native_batch donor_precision 0 1 2 3` and `python -m scripts.continual.donor_precision_score`. Skill_separation proposed the crossed experiment after projection. Primary implementation and verification. CPU 16.05 s prefix plus 279.84 s native and scoring.
