"""CL1898. Compare held views across other setups, entirely offline."""
from pathlib import Path
import cv2
from . import frame_fit_score as prior, aim_margin_review as review
from .aim_margin_render import ROOT, films, pair, cue, study

OUT = ROOT/"stationary.json.gz"


def attempt(j):
    i = j+698000
    record = prior.trial(i)
    seed,rig,lens,sensor,blade,poses,error,_ = prior.setup(i)
    class Side(prior.optics.Rig):
        def table(self):
            return lens
    def capture(n,pose):
        return prior.study.still(Side(**vars(rig)),sensor,seed+1000*n,pose)
    warning = review.inspect(capture(0,blade))
    change = warning["tilt"] if warning else 0.
    actual = change+error if change else 0.
    lens = prior.moved(lens,0.,actual)
    checks = [prior.study.grade(capture(2+k,p)) for k,p in enumerate(poses)]
    complete = all(t["both"] for t in checks)
    record["warning"] = warning
    record["modes"]["margin"] = dict(checks=checks,complete=complete,
              pair=complete and all(record["wrist"]),angle=actual)
    if not actual:
        assert checks==record["modes"]["original"]["checks"]
    return record


def main():
    cv2.setNumThreads(1)
    rows = [attempt(i) for i in range(96)]
    files = [ROOT/"SUPPLEMENT.md",Path(__file__),*(Path(m.__file__) for m in
             (review,review.held_view,review.held_view.marks,cue,prior,prior.study,
              prior.tool,prior.optics,prior.study.tool,prior.drift_views,prior.study.separation))]
    study.sessions.base.write(OUT,dict(rows=rows,cpu=pair.cpu(),pins=films.src.pins(files)))


if __name__=="__main__":
    main()
