# Independent replay of two mixed practice courses

[Results](summary.json) · [Reissue](../../scripts/experimental/tt960_reissue.py) · [Auditor](../../scripts/experimental/tt960_practice_audit.py)

Reissue the saved near commands for every point in all 48 completed streaks. Check actual physical replies, near credits, native trajectory and full CAD clearance. The first command changes in nine games occurred on the same physical arrival in both replays.

| Course | Legal | Replies | High arrivals returned | Distinct flight patches | Samples | Minimum clearance |
|---|---:|---:|---:|---:|---:|---:|
| TT957 | 100 | 99 | 3/3 | 20 | 101,207 | 12.17 mm |
| TT958 | 96 | 95 | 3/5 | 23 | 98,808 | 14.86 mm |

No penetration samples. Flight patches refer to incoming trajectories intersecting the geometric atlas. They do not count actual paddle contacts. An arrival is high here if a supported point reached 1.25 m. The TT957 player made one actual high contact.

The two reissue processes used the archived runner as a standalone file. Run `python scripts/experimental/tt960_reissue.py early 0` and `python scripts/experimental/tt960_reissue.py edit 1` to produce the point files in `/tmp/pre960`. The auditor imports missing archived files and verifies them, including source and runner hashes. The tests verify the saved reissues in place.
