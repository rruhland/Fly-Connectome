"""Public CL2095 integration on archived timings and native altered arm windows."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import shared_reach138_live as app,shared_reach138_integrity as audit
from . import shared_reach138_install as install
from .shared_reach138_cases import ROOT,read,write,prior

OUT = ROOT/"adapter.json"


def expected(game,i,records,limits):
    by_time,cues = {},{}
    step,lo,hi = limits
    for p,k,j,m,offset,trial,ticks in prior.archive.windows(game):
        if j==0:
            continue
        r = records[(i,k,j)]
        _,at,cue = ticks
        assert len(r["pre"]["q"])==cue-at
        new = r["new"]
        length = min(46,len(new["q"]),len(p["obs"])-cue+offset,
                     m.get("recovery",cue+46)-cue)
        if new["grades"][0]["hit"]:
            length = min(length,(round(new["grades"][0]["approach"][0]*480.)+7)//8)
        contact = p["placements"]["delivered"][j]["near_contact"]
        if contact:
            length = min(length,contact["step"]-cue+offset)
        assert length>4
        q = np.vstack((r["pre"]["q"],new["q"][:length]))
        u = np.vstack((r["pre"]["u"],new["tape"][:length]))
        ref = np.array(p["obs"][at-offset][3][:5])
        for t,(pose,rate) in enumerate(zip(q,u,strict=True),at):
            assert t not in by_time
            by_time[t] = pose,ref,rate
            ref = np.clip(ref+step*rate,lo,hi)
        cues[cue] = r
    return by_time,cues


def run():
    from . import rival_stride63 as stride,rival_clock38_trial as library
    from . import rally_continuation95 as old,intercept_games as public
    modules = (old,old.source,old.high,stride,stride.live,stride.job,library,public,stride.job.game,
               stride.job.guard,stride.job.earlier,prior.archive,audit,install,app)
    files = {Path(__file__),*old.update.sources(),*(Path(m.__file__) for m in modules)}
    data = read(audit.OUT,files)
    records = {tuple(t["index"][2:]):t for t in data["rows"]}
    read(install.OUT,files)
    skill = app.load(files)
    Controller = app.extend(old.Controller,skill)
    wide = prior.live.load(files)
    optical,_ = stride.sample.trained(files)
    arms = library.load(files)
    opening = stride.opening.load(files)
    balance = old.high.load(files)
    result = []
    with public.context(),stride.job.guard.supported():
        for writes in (False,True):
            a = stride.job.player("original",[])
            a.flight = stride.live.Track(optical,True)
            a.retarget = old.update.Memory(writes=writes)
            app.seed(a,wide)
            assert a.retarget.map.n==wide.eye.n==183
            for i in range(24):
                path = ROOT.parent/"cl2095_rally_continuation"/f"carry-{i}.json.gz"
                files.add(path)
                game = prior.archive.read(path)["game"]
                who = Controller(a,*arms,opening=opening,balance=balance,response="hold",wide_skill=wide)
                who.begin((-1,1)[i%2])
                windows,cues = expected(game,i,records,who.limits)
                views = dict(game["samples"])
                error,steps,used = 0.,0,0
                for point in game["points"]:
                    who.point()
                    for obs in point["obs"]:
                        receipt,x,q,ref = obs
                        t = a.phase
                        q,ref = np.array(q),np.array(ref)
                        expected_rate = None
                        if not writes and t in windows:
                            pose,goal,expected_rate = windows.pop(t)
                            q[:5],ref[:5] = pose,goal
                        u = who.step(receipt,x,q,ref,views.pop(t,None))
                        steps += 1
                        if t in cues:
                            r = cues.pop(t)
                            assert who.branch=="shared_reach" and who.current["cue"]==t
                            assert who.current["front138"]==r["front"]
                            used += 1
                        if expected_rate is not None:
                            err = float(np.max(abs(u-expected_rate)))
                            assert err<1.e-7,(i,t,err,u,expected_rate)
                            error = max(err,error)
                assert not views and not cues and (writes or not windows)
                assert who.samples==game["samples"]
                assert [m["tick"] for m in a.requests]==[m["tick"] for m in game["requests"]]
                result.append(dict(writes=writes,game=i,cues=used,steps=steps,error=error,
                                   memory=a.retarget.signature()))
                if not i%6 or i==23:
                    print(result[-1],process_time(),flush=True)
            assert writes==(a.retarget.map.n>183)
    write(OUT,files,rows=result,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8500)
    run()
