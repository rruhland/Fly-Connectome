"""Separate the causal contributions of changing a point's opening and its later strokes."""
import argparse
from pathlib import Path
from statistics import median
from unittest.mock import patch

from . import tt527_shadow_replication as source
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt530_role_crossover")
PLAN = ROOT / "protocol.json"
COURT = source.prior
ROLES = ("opening", "later")


class Opening(COURT.live.Shadow):
    """Give the full correction only on the first eligible visual approach in a point."""
    @property
    def DOSE(self):
        return .04 if not self.starts else 0.


class Later(COURT.live.Shadow):
    @property
    def DOSE(self):
        return .04 if self.starts else 0.


def seal():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        p = _read(PLAN)
        if any(_hash(Path(f)) != value for f, value in p["pins"].items()):
            raise ValueError("Crossover source changed")
        return p
    p = _read(source.PLAN).copy()
    p["pins"] = {str(f): _hash(f) for f in (Path(__file__), source.PLAN, source.ROOT/"results.json",
                                           COURSE_FILE, Path(COURT.live.__file__), Path(COURT.live.separated.__file__))}
    p.update(roles=ROLES, decision="Reused full 24 TT527 games. Assign only the .04 correction's availability. "
             "Opening changes the first visually eligible receive per point only. Later changes every eligible "
             "receive except the first. Exact original controller, no referee signal, no learned update. Test "
             "which correction sustains the record, and whether either raises the full median while improving "
             "more streaks than it shortens without extra immediate faults. Only then advance to fresh games.")
    _write(PLAN,p)
    return p


COURSE_FILE = Path(COURT.__file__)


def play(i_part, core, parts):
    p = seal()
    COURT.T.C.worker((core,))
    for i in range(i_part, 24, parts):
        for label, cls in (("opening", Opening), ("later", Later)):
            # Class binding changes only the correction amount at a public visual trigger.
            with patch.object(COURT.live, "Shadow", cls), patch.object(COURT, "ROOT", ROOT/label), patch.object(COURT, "PLAN", PLAN):
                COURT.ROOT.mkdir(exist_ok=True)
                COURT.play_stream(p, i, "shadow")


def grade():
    p = seal()
    base = _read(source.ROOT/"results.json")
    rows = []
    for prior_row in base["rows"]:
        i = prior_row["index"]
        row = prior_row.copy()
        for label in ROLES:
            data = _read(ROOT/label/f"streak-{i:02d}-shadow.json.gz")
            COURT.MATCH.verify_stream(data, p, i)
            if not data["complete"] or data["plan_sha256"] != _hash(PLAN):
                raise ValueError("Incomplete crossover")
            for point in data["points"]:
                values = [s["amount"] for s in point["starts"]]
                expected = [.04 if (j==0) == (label=="opening") else 0. for j in range(len(values))]
                if values != expected:
                    raise ValueError("Unexpected public action schedule")
            row[label] = data["returns"]
        rows.append(row)
    stats = {}
    for label in ("stock","shadow",*ROLES):
        x = [r[label] for r in rows]
        stats[label] = dict(total=sum(x),median=median(x),zero=x.count(0),best=max(x),
                            higher=sum(r[label]>r["stock"] for r in rows),lower=sum(r[label]<r["stock"] for r in rows))
    _write(ROOT/"results.json", dict(rows=rows,roles=stats,protocol=_hash(PLAN)))
    print(stats)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("seal","play","grade"))
    ap.add_argument("--part",type=int,default=0)
    ap.add_argument("--parts",type=int,default=1)
    ap.add_argument("--core",type=int,default=0)
    args = ap.parse_args()
    if args.stage == "seal": seal()
    elif args.stage == "play": play(args.part,args.core,args.parts)
    else: grade()
