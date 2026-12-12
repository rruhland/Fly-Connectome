# Seven-second wrist-only comparison

On the same six historical TT1090 wrist releases, [gentler depth control](../tt1095_depth_feedback/README.md) survived **6/6** against **5/6**. One worn trial changed from a drop at command 103 to 22 verified bounces. In the other two worn trials the new rule completed one fewer bounce each. Each run began with the unchanged table tennis estimates, updated from that drop only, and used TT1064 spacing.

| Profile | TT1069 at seven seconds | Gentler depth control |
|---|---|---|
| Worn | 22, 22, 5 then drop | 21, 21, 22 |
| Stiff | 24, 24, 24 | 24, 24, 24 |

Capped trials are right censored. No additional release was opened. The comparison cannot establish reliability over forty seconds. All changed movements passed command reconstruction, independent physical flight counting and native command replay with at least 2.51 mm of blade clearance. Reissue did not render RGB again.

[Protocol](protocol.json) · [Results](summary.json) · [Script](../../scripts/experimental/tt1097_depth_transfer.py) · [Matched exposure](../tt1098_depth_audit/README.md)
