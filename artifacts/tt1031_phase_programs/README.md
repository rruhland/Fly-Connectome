# TT1031 · Learning how to change a complete swing

Shared changes to the original drive rescued eight of 23 TT969 practice faults with no lost wins. The mean net gain under small perturbations was 7.5. The original target of ten net gains remained unmet.

The [learner](../../scripts/experimental/tt1031_phase_programs.py) groups the public approach at +6 by time, position and height. Within each group it fits one timing delay and three cosine coefficients for each of five joints. Each trajectory depends on the estimated time left and the current or earlier feedback commands. In practice, four rounds of opposite changes update a distribution over all coefficients together. A teacher rewards successful returns and breaks ties using the quality of failed contacts. Small changes to the best six candidates check whether gains survive perturbation.

The original optical drive is reconstructed from observed actions and encoders. The isolated teacher supplies actual feedback on the altered drives. Playing live would also change the optical controller's subsequent observations. No live-game credit follows from this rehearsal.

[Protocol](protocol.json) · [Results](summary.json) · [Practice policy](policy.json) · [Combined test](../tt1032_blended_stroke/README.md)
