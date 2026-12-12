# Verified 340-return rally under native physics

[Enrollment](METHOD.md) · [Online game](carry-02.json.gz) · [Independent replay](witness-02.json.gz) · [Replay implementation](../../scripts/experimental/tt872_witness.py)

The third preassigned start produced **340 uninterrupted legal returns**. Assignment 7600 had no playable feed. The prescribed continuation, 3704, began at zero. The opponent returned every legal shot. The sole arm fault ended the streak at 340.

Replay checked the chain of public commands and carried memory from the end of TT892 through the first three assignments. The third assignment started with 198 faults, 7,258 legal awards and 255 left skill records. The ending counts were 199, 7,598 and 255. All 32,697 control records matched, including 14 before the second serve and 32,683 in the rally. Native events and placements matched the saved digests. CAD clearance over 261,568 solver and terminal samples showed zero penetrations. Minimum signed distance was 10.16 mm and the minimum terminal distance was 17.95 mm. Reissue took 556 CPU seconds.

The frozen, empty and resetting controls reproduced the active commands. The former motor had 228 returns on this assignment. These observations do not attribute the streak to online learning. The wider partner is assessed separately.

To repeat the independent replay from the repository environment, use the following Python code.

```python
from scripts.experimental import tt905_confirmation as H

with H.context(), H.E.context('carry'):
    H.C.W.run(2)
```
