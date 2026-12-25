# CL996 · Seeing a drop coming

[Protocol](PROTOCOL.md) · [Observer and replay](../../scripts/continual/ready_view.py) · [Results](results.json)

**A visibility check identified 16 of 22 missed activations before release, without flagging any of the 106 accepted drops.** The check asks whether the detector has a stationary ball reference and usable image strips on both sides of it. The three misses introduced by changes to the starting posture were all visible in advance. Checking only for a stationary reference caught just these three.

| Simulated histories | Flagged misses | Unflagged misses | Unnecessary warnings | Held descents flagged |
|---|---:|---:|---:|---:|
| [CL992](../cl992_slip_history/README.md) | 8 | 2 | 0/70 | 1/8 |
| [CL995](../cl995_failure_repeat/README.md) | 8 | 4 | 0/36 | 0/4 |

A lack of warning says little about whether the ball is still held. Eleven of 12 held descents had adequate initial reference quality. **Never grant movement on this basis.** No releases were recovered or newly accepted. This diagnostic could support a future request to reposition the held ball before dropping it. Any extra wait, positioning help or abandoned attempt must be counted.

Re-render all initial observations using the original simulated controller and verify exact detections and movement through the pre-release prefix. At receipt of the tenth external packet, even if the ball was missed, read [CL717](../../scripts/continual/separation.py)'s lock and two strip validity flags. The latest such read was 100 ms before the simulated release. No release clock, future image or hidden state enters the check. Score the warning against the unchanged recorded activation on that offer. Both panels had already been examined. This is a retrospective result in a simulated view of supporting fingers. Real hand appearance, timing and the available duration of a stationary hold are unverified.

Run `python -m scripts.continual.ready_view` with CL995 dependencies. 115.44 Python CPU seconds excluding Node. No hardware or live changes.
