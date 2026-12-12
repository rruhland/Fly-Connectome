# Learning a repair from the observed failure

On 23 historical TT969 failures on distinct launches, the teacher repaired **11**. Seven paid on the first attempt, three on the second and one on the third. No fourth attempt paid. All 11 came from the 16 shots that had touched the paddle. All seven misses remained failures. Ten repairs held up under at least six of eight smooth perturbations. The study stopped below the required 12 repairs.

Start from the logged feedback drive at control six. The training teacher uses the measured physical departure and miss vector, a later archived public camera reading at control eight, and a learned joint response. Solve for a more central landing and strike in bounded signed rate increments, then convert to a change of feedback drive. The physical command stays clipped. Each failed trial supplies a new estimate of how the departure and offset changed along the tried direction.

The 64 physical practice attempts and 88 perturbation trials used the TT951 isolated referee. The latter paid 77 times. The perturbations vary the movement on the **same** arrival. This offers no evidence about new arrivals, reissued native games or streak length. The [next study](../tt1038_motion_rehearsal/README.md) explores an earlier teacher on other launches.

[Protocol](protocol.json) · [Results](summary.json) · [Training records](lessons.json.gz) · [Script](../../scripts/experimental/tt1036_bounded_teacher.py)
