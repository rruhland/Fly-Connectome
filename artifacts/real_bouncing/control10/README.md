# Control 10 · Selective inverse updates

[Protocol](PROTOCOL.md) · [Development](dev.json) · [Nominal](nominal.json) ·
[Load](load.json) · [Lag](lag.json) · [Learner](../../../scripts/continual/bounce_compete.py)

| Role | Nominal | Load | Lag | Total | First 1.5 s | 12–20 cm rises |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CL694 | 31 | 38 | 32 | 101 | 42 | 50 |
| Cold | 21 | 20 | 17 | 58 | 40 | 20 |
| Frozen Goal inverse | 38 | 37 | 46 | 121 | 41 | 73 |
| Acknowledged updates | 46 | 45 | 25 | 116 | 42 | 75 |
| Competitive, reset | 40 | 36 | 58 | 134 | 41 | 81 |
| Competitive, carry | 42 | 43 | 36 | 121 | 39 | 59 |
| Carry with rotated labels | 33 | 54 | 32 | 119 | 42 | 65 |

CL646 projected the shared inverse onto achieved changes and velocity.
At each even horizon the new learner compares the inverse from the table
with one refitted on completed exchanges. Each is evaluated on the
newest outcome before fitting it. Their absolute command error difference
divided by .01 plus their combined error contributes to a running sum.
That sum divided by eight plus the square root of the sample count gives
the new inverse weight, clipped to [0,1]. Each odd horizon retains the
table inverse. The mixed command remains a continuous joint increment.
Velocity uses the interval between observed encoders. A proposal never
updates this memory without readback and subsequent feedback.

**Carry failed.** Compared with starting fresh it won two drops and lost
five, down 13. It tied freezing overall, with four wins and six losses.
The first drop in each panel is necessarily identical to starting fresh.
The rotated control lost only two total rises to carry and beat it in the
loaded panel. The evidence does not support persistent motor updates.
Keep sensor registration separate from motor memory.

Within-drop competition improved on freezing by 13, including 12 on lag.
It gained on five drops, lost on three and tied four. Excluding the
largest gain leaves three. It lost one rise in aggregate under load.
The early count tied freezing. These matched drops give a candidate for
an independent test with realistic sensor timing. They provide no
physical evidence. The original CL694 and cold use their historical
internal reference updates. Only issued and competition arms explicitly
train on the Sandbox bus acknowledgements.

Use the [Control 07 environment](../control07/README.md) and run
`python -m scripts.bouncing.compete_score dev nominal load lag`. The
development panel also checks exact agreement with the Control 09
frozen motor result for seed 11801 after extracting the common controller.
The JSON delta field remains relative to CL694. First change is measured
in 30 Hz exchanges, indexed from zero.
