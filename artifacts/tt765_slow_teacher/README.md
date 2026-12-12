# Can a slow ball be returned from the same camera cue?

**The training teacher saved nine of eleven faults, including both immediate failures.** It retained all six earlier successes. Use every historical TT756 approach with more than 8.5 controls remaining to y = −1.53 m at cue +10. Grant the frozen TT476 teacher an earlier start at that cue and up to 34 commands, in place of the deployed controller's 20. The original trajectory through onset, incoming identity and all 17 event and command reissues were checked in native physics. Of 15 successful strokes, 13 hit after tick 20.

This comparison deliberately identifies slow cases using a later observation. It establishes recoverability for these particular shots. The teacher is never called by the field in [TT766](../tt766_continuous_drive/README.md). The two failures were lessons 03 and 13. These receipts are historical and do not constitute streaks. The teacher used 337.5 worker CPU seconds, including the cost of reconstructing the full prefixes from launch.

[Protocol](protocol.json) · [Report](summary.json) · [Code](../../scripts/experimental/tt765_slow_teacher.py)

Run the following in the environment described in the handoff. Existing files are checked and skipped. A clean reproduction can start with only the pinned protocol in this folder, preserving all dependencies.

```bash
m=scripts.experimental.tt765_slow_teacher
for i in 0 1 2 3; do python -m "$m" "$i" & done
wait
python -m "$m" report
```
