# CL1134 · The learned response underestimates some successful lifts

[Protocol](PROTOCOL.md) · [Diagnostic](../../scripts/continual/flight_margin.py) · [Results](results.json)

After 23 active second contacts with CL1128 recall, 10 balls left before a third contact and eight third contacts lacked active lift. For those eight, an optimistic model at the first provisional cue could meet a level-blade speed floor on three at the nominal time. Only one still qualified across ±1 exchange with a common movement. None survived an additional smoothness constraint. Removing the aim constraint restored three. For shared the corresponding counts on ten failed third contacts were three, two, one and four.

The bound also fails on actual successes. Among five successful pairs with each player only one with recall and zero with shared passed the timing range. On 112823 recall the nominal model allowed −9 mm/s against an estimated 151 mm/s floor. The actual third contact came 43 ms later at 130 mm/s and rose 47 mm. On 112816 the model allowed 43 against 50, while the actual contact came 25 ms later at 92 and rose 89 mm.

The optimization freezes the public response model at a single prefix and relaxes quantization. Later observations change the predicted response and arrival time. Avoid using the bound to veto movement or to infer physical impossibility. Look separately at why balls leave the paddle and what happens after a successful return.

Run `python -m scripts.continual.flight_margin` for offline analysis only. Python CPU 7.72 s.
