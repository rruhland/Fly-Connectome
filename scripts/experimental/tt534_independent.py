"""Prospective comparison of the frozen camera-only learned policy on new starts."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import tt530_fresh_crossover as paired
from . import tt534_camera_selector as visual
from .tt4_transfer_trial import _hash, _read, _write

ROOT = visual.ROOT/"independent"
PLAN = ROOT/"protocol.json"


def seal():
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f)) != h for f,h in p["pins"].items()):
            raise ValueError("Changed independent comparison")
        return p
    before=_read(visual.ROOT/"results.json")["summary"]
    for panel in before.values():
        a,b=panel["stock"],panel["visual"]
        if b["median"]<a["median"] or b["total"]<a["total"] or b["zero"]>a["zero"]:
            raise ValueError("Earlier cohort regressed")
    allocation=paired.trial.source
    with TemporaryDirectory(dir=ROOT.parents[1]) as temp:
        d=Path(temp)
        with patch.object(allocation,"ROOT",d),patch.object(allocation,"PLAN",d/"protocol.json"),patch.object(allocation,"SEED",5341224):
            original=allocation.register()
    p={k:original[k] for k in ("assessment","shots","continuation_ids","seed")}
    pins=(Path(__file__),Path(visual.__file__),Path(paired.__file__),visual.PLAN,
          visual.ROOT/"results.json",visual.learned.MODEL,allocation.PLAN)
    p.update(pins={str(f):_hash(f) for f in pins},selected="visual",
             decision="All 24 prospectively enrolled new initial serves against unchanged TT478. Stock "
             "and frozen camera-only TT534. Same native win carry as TT527. Record complete median, "
             "zeros, 5 and 10 returns, absolute and paired scores, initial retention, longest witness "
             "if appropriate. No policy selection or refitting on this set.")
    _write(PLAN,p)
    return p


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("seal","play","grade"));ap.add_argument("--part",type=int,choices=(0,1))
    ap.add_argument("--core",type=int)
    args=ap.parse_args()
    if args.stage=="seal":
        seal()
    else:
        # The paired runner already verifies hashes and the complete win-carry ledger.
        with (patch.object(paired,"ROOT",ROOT),patch.object(paired,"PLAN",PLAN),
              patch.object(paired,"QUALIFIED",{"visual":visual.VisualSelector})):
            if args.stage=="play": paired.play(args.part,args.core)
            else: paired.grade()
