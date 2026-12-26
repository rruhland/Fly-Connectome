# CL1206 · Exchange an actual count only when it reduces acceleration

CL1205 lost most of the idealized benefit in clipping and rounding. Keep the same original motor, updated joint models and CL1199 histories. At each active request compute the feasible increment it would actually issue. Use the CL1205 projection on this increment to name the strongest opposed joint pair. Consider one whole count exchanged in the indicated direction, retaining the sum. Require it to respect both sets of limits and reduce predicted squared acceleration as delivered. Require squared predicted pitch and mean speed error relative to the original command in units of the motor regularizers to be less than the fractional reduction in acceleration. No tuning on these offers.

Use CL1205 movement, retention, hold and learning tests unchanged. Check the projection direction, quantization, limits, cost and feedback on every request. If no improvement, stop this allocation family. Closed simulation only.
