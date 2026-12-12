# How reliably does the lift shorten the next exchange?

Run `python -m scripts.experimental.tt871_reply_sensitivity 0` and worker 1, then `report`. [Protocol](protocol.json) · [Results](summary.json)

Take the two TT870 lifts whose first shots landed in both arms and whose later scores fell. Reset each branch to the same TT861 prior. Keep the first opponent feed and the original motor commands through contact for each condition. Pair six new draws per launch from the first earned reply onward. Stop at four awards or point end. No scores count toward any streak evaluation.

On 9706 both versions reached four on all six draws. On 12307 original reached four on four draws and lift on two. This misses the planned test for a consistent near-term loss. The original collapse was sensitive to which reply arrived. No evidence here to reverse the TT870 decision.

Before collecting pairs, the opening equality check caught a memory class mismatch in the original branch. Both branches now use the same class with lift disabled on the control. The lottery check caught the native episode replacing a patched draw, so the plan and court now use the same seed override. No scored pairs from either attempt.
