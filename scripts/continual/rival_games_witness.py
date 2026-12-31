"""CL1970. Reproduce the arm, score, launches, events and extra lens from controls."""
from pathlib import Path
from unittest.mock import patch
import json
import sys
import numpy as np
from . import fresh_effort_witness as check
from .rival_games_native import ROOT,read,cpu,cameras,pins,earlier

OUT = ROOT/"witness.json"


def repeat(w,a,game,capture):
    opening,t = 0,0
    proofs = []
    image = {i:v for i,v in game["samples"]}
    assert len(image)==len(game["samples"])
    for point in game["points"]:
        step = a.exchange
        inputs = iter(point["obs"])
        def execute(*args,**kwargs):
            nonlocal t
            np.testing.assert_array_equal(a.joints[:5],next(inputs)[2])
            if t in image:
                view = cameras.capture.rival_rgb.inclination(capture())
                old = image.pop(t)
                if old is None:
                    assert view is None
                else:
                    np.testing.assert_array_equal(view,old)
            t += 1
            return step(*args,**kwargs)
        with patch.object(a,"exchange",execute):
            proof = w.replay(a,point,opening)
        assert next(inputs,None) is None
        opening = proof["count"]["closing"]
        proofs.append(proof)
    assert not image
    assert game["returns"]==opening and proofs[-1]["count"]["own_received_fault"]
    result = check.compact(proofs)
    check.check_points(game,result)
    return result


def verify(paths,deckfile,target):
    import cv2
    cv2.setNumThreads(1)
    sys.setrecursionlimit(7000)
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt462_streak_witness as oracle
    from . import intercept_games as study
    deck = json.loads(deckfile.read_bytes())["deck"]
    stock = study.game.game.cap.opening
    stand = stock.live.base.stand
    modules = (w,w.W,w.N,w.G.S.C.speed,far,study,study.game.game,stand,stock,check,oracle,
               cameras.capture,cameras.capture.rival_rgb)
    files = {Path(__file__),deckfile,*paths,*[Path(m.__file__) for m in modules]}
    ready = read(paths[0])["ready"]
    rows = []
    with (stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(ready) as (a,_),
          patch.object(w.N,"S",far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        stock.geometry(a.model,"stock")
        a.max_steps = 1000000
        with cameras.capture.lens(a) as capture:
            for i,path in enumerate(paths):
                data=read(path)
                assert i==data["i"] and data["ready"]==ready
                g = data["game"]
                for j,point in enumerate(g["points"]):
                    card,shot = oracle.required_serve(deck,i,j)
                    assert point["card"]==card and point["shot"]==shot
                proof = repeat(w,a,g,capture)
                rows.append(dict(i=i,points=proof,images=len(g["samples"]),score=g["returns"]))
                print(i,g["returns"],round(cpu(),2),flush=True)
    with target.open("x") as f:
        json.dump(dict(rows=rows,pins=pins(files),cpu=cpu()),f,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    verify([ROOT/f"early-{i}.json.gz" for i in range(24)],earlier.DECK,OUT)
