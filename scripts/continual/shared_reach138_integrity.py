"""Independent 480 Hz geometry replay, operational guard and altered nominal arm."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import shared_reach138_trial as test,shared_reach138 as live
from . import shared_reach138_flights as history,match_skill126_verify as verify
from .shared_reach138_cases import ROOT,prior,read,write

OUT = ROOT/"first-operational.json.gz"


def issue(stroke,packets):
    def step(k,q,ref):
        return stroke.step(packets[k] if k<len(packets) else None,q,ref)
    return step


def check(court,player,r,baseline,pilot):
    early,prep,bank,skill = player
    limits = court.limits
    ready,f,u,ref = test.approach((early,prep),r,limits)
    start,cut = history.state(r,"start"),history.state(r,"cut")
    changed,q,clear = verify.advance(court,start,cut,u)
    p = r["public"]
    packets = p["post"][:5]
    move = live.Stroke(bank,skill,ready,p["f"],q[-2])
    result = court.run(changed,{"policy":issue(move,packets)})
    verify.shadow.measure(court,changed,result,46)
    new = result["policy"]
    np.testing.assert_allclose(move.arrival,pilot["arrival"],atol=1.e-9,rtol=0.)
    np.testing.assert_allclose(move.code,pilot["options"]["policy"]["code"],atol=1.e-9,rtol=0.)
    act = np.array(new["tape"])
    n = min(len(new["q"]),46)
    replay,_,repeated,_ = test.approach((early,prep),r,limits)
    np.testing.assert_array_equal(repeated,u)
    review = live.Stroke(bank,skill,replay,p["f"],q[-2])
    replay = issue(review,packets)
    for k,y in enumerate(new["q"][:n]):
        rate = replay(k,y,ref)
        np.testing.assert_allclose(rate,act[k],atol=1.e-7,rtol=0.)
        ref = np.clip(ref+limits[0]*rate,*limits[1:])
    if new["grades"][0]["hit"]:
        assert 4.<60.*new["grades"][0]["approach"][0]
    guard = np.max(abs(act[4:n]-move.tape[:n-4]))>1.e-8
    return dict(key=r["key"],index=r["index"],branch=r["branch"],won=r["won"],front=ready.front,
                support=guard,pre=dict(q=q[:-1],u=u,clear=clear),old=baseline["grades"],new=new)


def run():
    files = {Path(__file__),Path(test.__file__),Path(history.__file__),Path(verify.__file__),
             Path(verify.shadow.__file__)}
    previous = read(prior.ROOT/"pilot-pilot.json.gz",files)
    old = {r["key"]:r["options"]["old"] for r in previous["rows"]}
    pilot = read(ROOT/"first-pilot.json.gz",files)
    target = {r["key"]:r for r in pilot["rows"]}
    player = (*live.load(files),prior.live.load(files))
    rows = [r for r in history.practice(files) if r["index"][0]=="2095"]
    result = []
    with prior.match.native(files) as court:
        for r in rows:
            data = check(court,player,r,old.pop(r["key"]),target.pop(r["key"]))
            result.append(data)
            if len(result)%50==0 or len(result)==len(rows):
                print(len(result),sum(t["support"] for t in result),
                      sum(t["new"]["grades"][0]["win"] for t in result),
                      sum(all(g["win"] for g in t["new"]["grades"]) for t in result),
                      sum(t["new"]["clearance"]["negative"]+t["pre"]["clear"]["negative"] for t in result),
                      process_time(),flush=True)
        assert not target and not old
    write(OUT,files,rows=result,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run()
