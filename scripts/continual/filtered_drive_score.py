"""Summarize modeled changes and public errors after CL1525's archived audit."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .filtered_drive import ROOT, TARGETS


def summary(rows):
    if [r["game"] for r in rows] != list(range(12)) or len({r["id"] for r in rows}) != 12:
        raise ValueError("Require the complete, distinct CL1516 nominal roster")
    predicted = np.array([r["effect"] for r in rows])
    public = np.array([r["public"] for r in rows])
    checks = [r["diagnostics"] for r in rows]
    centered = predicted[:, 2, [0, 1, 6]]
    anchored = np.array([c["old1"]["anchored"][2] for c in checks])[:, [0, 1, 6]]
    errors = np.mean(abs(public-centered), axis=0)
    baseline = np.array([r["base_error"][2] for r in rows])
    both = sum(all(r["projection"].get(k, {}).get("passes", False) for k in TARGETS) for r in rows)
    counts = {}
    for mode in ("pulse", "expanded"):
        s = np.array([c[mode+"_window"] for c in checks])
        counts[mode] = dict(rank_two=sum(r[mode]["rank"] == 2 for r in rows),
            second_at_center=[float(min(s[:, 2, 1])), float(max(s[:, 2, 1]))],
            second_min=float(s[:, :, 1].min()), second_median=np.median(s[:, :, 1], axis=0).tolist())
    for name in TARGETS:
        cases = [r["projection"][name] for r in rows if name in r["projection"]]
        sign_stats = {}
        for sign in ("-1", "1"):
            label = name+sign
            k = int(name == "angle")
            outcomes = [c["arms"][sign] for c in cases]
            extra = [d[label] for d in checks if label in d]
            sign_stats[sign] = dict(passes=sum(a["passes"] for a in outcomes),
                free_passes=sum(a["passes"] for a in extra),
                affected=sum(bool(a["axes"]) for a in extra),
                reversed=sum(int(sign)*a["effect"][2][k] < 0 for a in outcomes))
        counts[name] = dict(signs=sign_stats, passes=sum(r["passes"] for r in cases))
    return dict(n=len(rows), old_full=sum(r["old_pass"] for r in rows),
                old_stops=sum(bool(c["old1"]["axes"]) for c in checks),
                predicted_drive_up_all_offsets=int(np.all(predicted[:, :, 0] > 0, axis=1).sum()),
                predicted_drive_median=np.median(predicted[:, :, 0], axis=0).tolist(),
                public_drive_down=int((public[:, 0] < 0).sum()),
                public_median=np.median(public, axis=0).tolist(),
                anchored_drive_up=int((anchored[:, 0] > 0).sum()),
                absolute_error=errors.tolist(), anchored_error=np.mean(abs(anchored-public), axis=0).tolist(),
                zero_error=np.mean(abs(public), axis=0).tolist(),
                center_mm=float(1000*np.median(np.linalg.norm(baseline[:, 3:6], axis=1))),
                both=both, plausible=bool(both >= 8 and errors[0] < .05 and errors[1] < .5), **counts)


def read():
    data = json.loads((ROOT/"results.json").read_text())
    for file, expected in data["pins"].items():
        assert sha256(Path(file).read_bytes()).hexdigest() == expected, file
    return summary(data["rows"])


if __name__ == "__main__":
    print(json.dumps(read(), allow_nan=False, indent=2))
