# CL1967 · What kinds of variation are missing?

Compare the physical TT2260 rival's completed shots with the published
rally-ball dataset in D'Ambrosio et al., ICRA 2025. The dataset is
already the source of simulated point launches and therefore cannot be
an independent benchmark of transfer. It is a reference for ball pace
and spin immediately following a strike by a mixture of humans and
robots. It has no paired player identity, SO-101 reach label or natural
sequence information for this comparison.

Use the complete CL1790 original 24 games with 130 total arm returns.
Separate incoming first shots from the rival, later physically reactive
rival shots and returned learner shots. Exclude the table and initial
launch. Use separation state rather than pre-contact velocity. Compare
speed, direction, horizontal motion, vertical velocity, angle, height
over the playing surface and spin. Compare marginal quantiles, fraction
of public rally states outside simulated ranges and local coverage of
the joint speed, spin and lateral-speed distribution. Restrict the
reference to the incoming direction for the primary opponent comparison,
report pooled and outgoing directions separately. Treat every real
shot equally. Do not use the unordered reference to infer switching
rates, qualify arm reach, tune the opponent or give the learner hidden
states. A gap can suggest a practice curriculum.
