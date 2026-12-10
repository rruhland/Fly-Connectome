"""Play the TT528 earned motor choice from camera/body observations alone."""
import argparse
from pathlib import Path
from statistics import median
from unittest.mock import patch

from . import tt528_next_receipt as learned
from . import tt530_fresh_crossover as comparison
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt534_camera_selector")
PLAN = ROOT / "protocol.json"
COURT = comparison.trial.COURT


class VisualSelector(COURT.live.Shadow):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.selected = _read(learned.MODEL)["selected_context"]
        self.cue = None

    def command(self, x, q, ref, stride, lo, hi):
        self.cue = (x,q)
        return super().command(x,q,ref,stride,lo,hi)

    @property
    def DOSE(self):
        # At the first recognized approach keep stock. At the second choose
        # using the stored practice result, and leave the next approach to stock.
        if len(self.starts) % 2 == 0:
            return 0.
        context, _ = learned.context(*self.cue)
        return .04 if context == self.selected else 0.


def seal():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        p = _read(PLAN)
        if any(_hash(Path(f)) != h for f,h in p["pins"].items()):
            raise ValueError("Changed policy or complete-game roster")
        return p
    paths = (Path(__file__), Path(COURT.__file__), Path(COURT.live.__file__),
             Path(COURT.live.separated.__file__), Path(learned.__file__),
             learned.PLAN, learned.MODEL, comparison.PLAN)
    p = dict(pins={str(f):_hash(f) for f in paths}, selected=_read(learned.MODEL)["selected_context"],
             cohorts=["original16","cross24"],
             decision="Frozen context learned from 28 randomized real practice streaks. Protect the first "
             "optically recognized receive, then alternate between a conditional correction and stock. "
             "A visual outward departure rearms the next inward approach. No scoreboard, collision detector, "
             "official bounce, receipt count, width, release ID or opponent target is an action input. "
             "Compare the 16 TT528 assessment starts and 24 separately allocated TT530 starts. Both baseline "
             "panels are previously played, neither trained the context. All games included. No threshold "
             "tuning or episode-specific decisions.")
    _write(PLAN,p)
    return p


def deck(cohort):
    if cohort=="original16":
        return _read(learned.PLAN)["decks"]["held"]
    return _read(comparison.PLAN)


def play(part,core,parts):
    seal()
    COURT.T.C.worker((core,))
    for cohort in ("original16","cross24"):
        p = deck(cohort)
        out = ROOT/cohort
        out.mkdir(exist_ok=True)
        with (patch.object(COURT.live,"Shadow",VisualSelector), patch.object(COURT,"ROOT",out),
              patch.object(COURT,"PLAN",PLAN)):
            for i in range(part,len(p["assessment"]),parts):
                COURT.play_stream(p,i,"shadow")


def grade():
    seal()
    stats, rows = {}, {}
    for cohort in ("original16","cross24"):
        p=deck(cohort)
        records=[]
        for i,c in enumerate(p["assessment"]):
            stock_path = (learned.path("held","stock",i) if cohort=="original16"
                          else comparison.ROOT/f"streak-{i:02d}-stock.json.gz")
            baseline=_read(stock_path)
            v=_read(ROOT/cohort/f"streak-{i:02d}-shadow.json.gz")
            for g in (v,baseline):
                COURT.MATCH.verify_stream(g,p,i)
                if not g["complete"]: raise ValueError("Incomplete streak")
            if v["plan_sha256"] != _hash(PLAN):
                raise ValueError("Unregistered policy")
            amounts=[s["amount"] for point in v["points"] for s in point["starts"]]
            records.append(dict(id=c["id"], index=i, width=c["exposure"], stock=baseline["returns"],
                                visual=v["returns"], cues=len(amounts), corrections=amounts.count(.04)))
        rows[cohort]=records
        stats[cohort]={}
        for label in ("stock","visual"):
            x=[r[label] for r in records]
            stats[cohort][label]=dict(total=sum(x),median=median(x),zero=x.count(0),best=max(x),
                                     longer=sum(r[label]>r["stock"] for r in records),
                                     shorter=sum(r[label]<r["stock"] for r in records))
    _write(ROOT/"results.json",dict(protocol=_hash(PLAN),rows=rows, summary=stats))
    print(stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("seal","play","grade"))
    parser.add_argument("--part",type=int,default=0)
    parser.add_argument("--parts",type=int,default=1)
    parser.add_argument("--core",type=int,default=3)
    opts=parser.parse_args()
    if opts.stage=="seal": seal()
    elif opts.stage=="play": play(opts.part,opts.core,opts.parts)
    else: grade()
