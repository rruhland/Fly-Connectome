# Treat saturated controls as bounds on the demonstrated movement

**Stop.** An interval fit gained one nominal legal return on pupil states and lost four on the separate teacher preparations. Neither interval fit met the improvement criteria.

Of 48,000 single-joint drive targets from 960 teacher movements, 17,353 were at the feasible limit. The signed request prior to clipping is available in these teaching records. Clipping those requests to both the maximum rate and remaining joint travel reproduced every attained reference increment. A clipped movement gives a one-sided constraint on the drive, allowing a stronger latent request to map to the same actual command. For each local fit alternate a ridge solve and projection onto those constraints.

| Target rule | Pupil / 148 | Teacher / 250 |
|---|---:|---:|
| Achieved increments | 133 | 233 |
| Bounds on all ten controls | 134 | 229 |
| Bounds on first five | 133 | 229 |
| Unclipped requests | 127 | 223 |

All arms use the same TT655 optical observation and measured body feedback. The two baseline columns were verified against each individual TT655 and TT662 label. Fit queries took 0.56 CPU seconds within a 36.7 second comparison.

[Protocol](protocol.json) · [Limits](fit.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt663_bounded_drive.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt663_bounded_drive "$i" & done
wait
python -m scripts.experimental.tt663_report
```
