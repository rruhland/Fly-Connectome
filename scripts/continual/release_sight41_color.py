"""CL2041. Post hoc color-only changes on four selected shifted settings."""
from unittest.mock import patch
from time import process_time
import json

from .release_sight41_report import scene,fit,archive,ROOT,review,models,summary,POSITIVE

ROOMS = (0,3,6,9)
PALETTE = {"darker":(65,108,158),"neutral":(85,92,114)}
BASE = (126,154,185)


def rerender(name,i):
    class Recolored(scene.Rounded):
        def __init__(self,*args):
            super().__init__(*args)
            assert self.color==BASE and self.shift
            self.color = PALETTE[name]
    with patch.object(scene,"Rounded",Recolored):
        result = scene.run("shift",i)
    return dict(result,color=PALETTE[name])


def run():
    import cv2
    cv2.setNumThreads(1)
    assert fit.inputs()==fit.LOCK.read_text()
    baseline = fit.cases("shift")
    readout = models()
    metrics = {}
    seconds = 0.
    for name in ("base",*PALETTE):
        groups = []
        for i in ROOMS:
            g = baseline[i]
            if name!="base":
                path = ROOT/f"color-{name}-{i}.json.gz"
                if not path.exists():
                    archive.save(path,rerender(name,i))
                g = archive.load(path)
                assert tuple(g["color"])==PALETTE[name] and g["i"]==i
                seconds += g["cpu"]
            groups.append(g)
        start = process_time()
        rows = [review(g,readout,None) for g in groups]
        conditions = dict(positive=POSITIVE,visible=scene.VISIBLE,hidden=("line",))
        conditions.update({key:(key,) for key in groups[0]["trials"]})
        methods = ("paired","motion","arc","learned","consistency")
        metrics[name] = {k:{label:summary(rows,k,v) for label,v in conditions.items()} for k in methods}
        for k,a in metrics[name].items():
            print(name,k,a["positive"]["timely"],a["visible"]["observed"],a["hidden"]["observed"],flush=True)
        seconds += process_time()-start
    with (ROOT/"color.json").open("x") as f:
        json.dump(dict(study="CL2041",rooms=ROOMS,palette=dict(base=BASE,**PALETTE),
                       metrics=metrics,total_cpu=seconds),f,indent=2,default=lambda a:a.tolist())
        f.write("\n")


if __name__=="__main__":
    run()
