# Does the pooled reflex rescue difficult shots on the native court?

**Stop.** On the separate TT571 panel, the pooled reflex rescued one TT655 failure and spoiled two legal returns. All 57 signed finishes reproduced the same events, duration and legal result.

| Native finish | Legal on 19 flagged arrivals | Rescued vs unchanged | Lost vs unchanged |
|---|---:|---:|---:|
| Unchanged TT655 | 11 | 0 | 0 |
| TT700 pooled | 10 | 1 | 2 |
| Opposite | 8 | 1 | 4 |
| Earlier TT553 | 12 | | |

These 19 arrivals from 14 parent games are every historical TT571 observation meeting the TT699 warning. The TT655 nominal baseline and offsets were known. Only the TT568 pilot informed the choice of pooled gain. Reissue the exact native TT553 prefixes to cue +10 and check encoders and references against the public archive. Read that archived camera observation, execute using live native joint feedback and hold after ten controls. Each branch ends at the first scored outcome. Reissue uses the same saved handoff state. The trials cost 89.5 CPU seconds. No new starts, continuation, independent clearance verification or online performance claim.

[Protocol](protocol.json) · [Trials](summary.json) · [Implementation](../../scripts/experimental/tt701_native_centering.py)

```bash
m=scripts.experimental.tt701_native_centering
python -m "$m" design
for i in 0 1 2 3; do python -m "$m" "$i" & done
wait
python -m "$m" report
```
