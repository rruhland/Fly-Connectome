"""CL1995. Account separately for the one known CAD stop before recorded contact."""
from pathlib import Path
from unittest.mock import patch
import numpy as np

from . import rival_symmetry_match as motion

EDGE=[23,0,3]
evaluate=motion.evaluate


def clearance(court,example):
    begin,cut,p,t,m,hint=example
    at=m["start"]
    state,reason,path=court.advance(begin,cut,np.array(p["actions"][at:t])[:,:5])
    assert reason is None
    for key in ("state","q","prev","ref"):
        np.testing.assert_array_equal(cut[key],state[key])
    np.testing.assert_allclose(path,[obs[2][:5] for obs in p["obs"][at:t+1]],atol=1.e-7,rtol=0.)
    hit=p["placements"]["delivered"][m["j"]]["near_contact"]
    checks=[]
    compare=court.guard.violations

    def note(d,**kwargs):
        issues=compare(d,**kwargs)
        checks.append((float(d.time),issues))
        return issues

    n=motion.check_start(p,m,t)
    assert n==hit["step"]-t
    u=np.array(p["actions"][t:t+n])[:,:5]
    with patch.object(court.guard,"violations",note):
        _,reason,path=court.advance(cut,cut,u)
    assert reason=="clearance"
    time,errors=checks[-1]
    assert checks[-1][1] and not any(r[1] for r in checks[:-1])
    assert time<hit["time"] and len(path)<=n and hint["legal"]
    assert errors[0][:2]==("learner_racket","table") and errors[0][2]<-.003
    np.testing.assert_array_equal(path,[obs[2][:5] for obs in p["obs"][t:t+len(path)]])
    tape=np.zeros((46,5))
    tape[:n]=u
    grades=court.run(cut,{"actual":motion.env.fixed(tape)})["actual"]
    assert len(grades["q"])==len(path)
    np.testing.assert_array_equal(path,grades["q"])
    assert all(not a["hit"] and not a["win"] for a in grades["grades"])
    return dict(index=hint["index"],reason=reason,readings=len(path),logged_time=time,
                errors=errors,native_contact=hit["time"],native_win=hint["legal"],local=grades["grades"])


def run():
    saved=motion.store
    excluded=[]
    def eligible(role,files):
        files.update([Path(__file__),motion.ROOT/"CLEARANCE.md"])
        return motion_inputs(role,files)

    def trial(court,example,models,library):
        if example[-1]["index"]==EDGE:
            excluded.append(clearance(court,example))
            return dict(index=EDGE,result={"actual":{"grades":excluded[-1]["local"]}})
        return evaluate(court,example,models,library)

    def write(path,files,rows,checks):
        assert len(excluded)==1 and len(rows)==181
        rows=[r for r in rows if r["index"]!=EDGE]
        assert len(rows)==180
        saved(path,files,rows=rows,checks=checks,excluded=excluded)

    motion_inputs=motion.cases
    with patch.multiple(motion,evaluate=trial,store=write,cases=eligible):
        motion.run("settle")


if __name__=="__main__":
    run()
