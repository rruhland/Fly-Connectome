# CL256 · Two opening movements still miss the same two serves

[Protocol](PROTOCOL.md) · [Native check](../../scripts/continual/opening_limits.py) · [Results](results.json)

After the [16 paired games](../cl255_serve_games/README.md), replay every first serve with the early movement regardless of the retrieved precedent. All prefixes match through the decision. The three previous substitutions reproduce the issued active commands and awards. This diagnostic includes outcomes unobserved by either player during those games.

The early stroke touched 15 of 16 and made 10 legal returns. It recovered two of the original four losses and displaced four previous wins. Even choosing perfectly between the two strokes after seeing both outcomes gives 14 legal returns. The early movement contacted both unresolved shots, 6335 and 10775. Retire this pair as a solution to immediate failures. Improving the switch alone cannot recover those two. This small panel cannot establish a population limit.

Run python -m scripts.continual.opening_limits under CL161 settings. 45.40 worker CPU seconds.
