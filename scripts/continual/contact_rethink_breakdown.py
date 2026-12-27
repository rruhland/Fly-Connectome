"""CL1811 descriptive analysis of changed contacts, after all pilot decisions."""
import json
from pathlib import Path

import numpy as np

from .contact_rethink_score import direct, source, cpu, model, OUT

OUTPUT = model.ROOT / "breakdown.json"
LOCK = "5a653648bda88e5d68aecc55be77817b10dea6ec19c1b164a527935697f4bbbf"


def attempts(rows):
    """Exclude the unaltered movement from all opportunity counts."""
    wins = np.asarray([r["wins"] for r in rows], bool)[:, :, 1:]
    hits = np.asarray([r["hits"] for r in rows], bool)
    any_hit = hits[:, 0, 1:].any(1)
    approach = np.asarray([r["approach"] for r in rows], float)
    gap = approach[:, :, 1:4]-approach[:, :, 4:7]
    radius = np.linalg.norm(gap, axis=2)
    assert np.isfinite(radius).all()
    assert hits.shape == (len(rows), 3, 97) and (~wins | hits[:, :, 1:]).all()
    return dict(n=len(rows), contacts=hits[:, :, 1:].sum((0, 2)).tolist(),
                any_contact=int(sum(any_hit)), new_contact=int(sum(any_hit & ~hits[:, 0, 0])),
                legal=wins.sum((0, 2)).tolist(), any_legal=wins.any(2).sum(0).tolist(),
                max_legal=int(wins[:, 0].sum(0).max()),
                stable=int(wins.all(1).sum()), median_goal_gap_mm=float(np.median(radius[:, 0])*1.e3),
                median_best_gap_mm=float(np.median(radius.min(1))*1.e3),
                median_vertical_mm=float(np.median(gap[:, 0, 2])*1.e3))


def angles(row):
    hit, won, error = (np.asarray(row[k]) for k in ("hits", "wins", "angle_deg"))
    return dict(k=row["k"], role=row["role"], touched=int(hit.sum()), won=int(won.sum()),
                legal_angle=float(np.median(error[won])), missed_angle=float(np.median(error[hit & ~won])))


def report():
    assert source.digest(direct.OUT) == LOCK
    rows = source.read(direct.OUT)["rows"]
    scores = json.loads(OUT.read_text())
    groups = {name: attempts([r for r in rows if r["wins"][0][0] == won])
              for name, won in (("passes", True), ("failures", False))}
    return dict(**groups, contacts=list(map(angles, scores["taught"]["grids"])),
                changes=np.count_nonzero([r["chosen"] for r in rows], axis=0).tolist())


if __name__ == "__main__":
    data = report()
    with OUTPUT.open("x") as stream:
        json.dump(dict(**data, pins=source.pins((direct.OUT, OUT, Path(__file__))), cpu=cpu()), stream,
                  separators=(",", ":"), allow_nan=False)
        stream.write("\n")
