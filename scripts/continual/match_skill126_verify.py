"""Fixed historical controls and a separate 480 Hz clearance witness."""
from pathlib import Path
from time import process_time
import sys
from unittest.mock import patch
import numpy as np

from . import match_skill126_lead_trial as stage
from . import match_skill126_live as actor
from . import match_skill126_lock as support
from . import rival_floor_shadow as shadow
from .match_skill126_cases import match,live,ROOT,write,read,PRACTICE,CHECK,DEVELOP

OUT = ROOT/"verified.json.gz"


def advance(court,initial,state,tape):
    """Record the otherwise unmodified preparation separately from the controller."""
    import mujoco
    frames = []
    original = mujoco.mj_step
    def observe(model,data):
        original(model,data)
        frames.append(data.qpos.copy())
    with patch.object(mujoco,"mj_step",observe):
        final,reason,q = court.advance(initial,state,tape)
    if reason:
        raise ValueError(reason)
    assert len(frames)==8*len(tape)
    g = court.guard
    shadow_data = mujoco.MjData(g.model)
    v = dict(samples=len(frames),minimum=.025,negative=0)
    for pose in frames:
        shadow_data.qpos[:] = pose
        for _,_,distance in g.distances(shadow_data,horizon=.025):
            v["minimum"] = min(v["minimum"],float(distance))
            v["negative"] += int(distance<0.)
    return final,q,v


def preliminary(skill,limits,prep):
    _,window,tape,last = prep
    drive = actor.Early(skill,limits)
    ref = np.asarray(window[0][3][:5])
    commands = []
    for (receipt,packet,_,r),old in zip(window,tape,strict=True):
        if drive.used is None:
            np.testing.assert_allclose(ref,r[:5],rtol=0.,atol=1.e-8)
        u = drive.begin(receipt,packet,ref,np.asarray(last))
        last = old if u is None else u
        commands.append(last)
        ref = np.clip(ref+limits[0]*last,*limits[1:])
    return drive,np.array(commands),ref


def issue(drive,obs,tape):
    def step(k,q,ref):
        if k>=46:
            return np.zeros(5)
        return drive.step(obs[k][1] if k<len(obs) else None,q,ref,tape[k])
    return step


def check(court,skill,prior,case,prep,recorded=None):
    row,state,tape,obs = case
    start,window,before,last = prep
    p = row["public"]
    limits = court.limits
    drive,commands,ref = preliminary(skill,limits,prep)
    old = {"old":match.env.fixed(tape)}
    mode = "old"
    if drive.used is not None:
        mode = "rear"
        row.update(lead=len(commands)-drive.used,activation=drive.predicted)
        args = drive,prior,p["f"]
        control = actor.advance.Strike(*args,p["prev"],p["last"])
        old["control"] = issue(control,obs,tape)
    elif row["branch"] in ("rejoin","wait"):
        args = skill,prior,limits,p["f"],p["prev"],p["last"]
        test = actor.Revision(*args)
        for k in range(5):
            _,x,q,r = obs[k]
            test.step(x,q,r,tape[k])
        row.update(shift=test.shift,cost=test.stroke.info["cost"])
        if test.use:
            mode = "timed"
            old["control"] = issue(live.motor.Stroke(prior.banks,prior.eye,prior.lag,prior.body,
                                         limits,p["f"],p["prev"],p["last"],late=True),obs,tape)
            old["new"] = issue(actor.Revision(*args),obs,tape)
    if mode=="old" and row["branch"] not in ("rejoin","wait"):
        return None
    result = court.run(state,old)
    first = result["old"]
    nominal = first["grades"][0]
    assert (nominal["hit"],nominal["win"])==(row["hit"],row["won"]),row["index"]
    row["mode"] = mode
    if mode!="old":
        shadow.measure(court,state,result,46)
        if mode=="rear":
            # State after precisely the same arm preparation as in the archive.
            _,q0,clear0 = advance(court,start,state,before)
            np.testing.assert_allclose(q0,[o[2][:5] for o in window]+[p["q"]],rtol=0.,atol=1.e-7)
            moved,q1,clear1 = advance(court,start,state,commands)
            np.testing.assert_allclose(q0[:drive.used+1],q1[:drive.used+1],rtol=0.,atol=1.e-9)
            np.testing.assert_allclose(moved["ref"][:5],ref,rtol=0.,atol=1.e-8)
            strike = actor.advance.Strike(*args,q1[-2],commands[-1])
            altered = court.run(moved,{"new":issue(strike,obs,tape)})
            shadow.measure(court,moved,altered,46)
            result.update(altered)
            row["prefix"] = dict(old=dict(q=q0[:-1],u=before,clear=clear0),
                                 new=dict(q=q1[:-1],u=commands,clear=clear1))
            repeated,again,ref = preliminary(skill,limits,prep)
            np.testing.assert_array_equal(again,commands)
            replay = actor.advance.Strike(repeated,prior,p["f"],q1[-2],commands[-1])
        else:
            ref = np.array(p["ref"])
            replay = actor.Revision(*args)
            np.testing.assert_array_equal(first["tape"][:4],result["new"]["tape"][:4])
            np.testing.assert_array_equal(first["q"][:5],result["new"]["q"][:5])
        new = result["new"]
        count = min(46,len(new["q"]))
        reissue = issue(replay,obs,tape)
        for k,q in enumerate(new["q"][:count]):
            u = reissue(k,q,ref)
            np.testing.assert_allclose(u,new["tape"][k],rtol=0.,atol=1.e-8)
            ref = np.clip(ref+limits[0]*np.asarray(u),*limits[1:])
        if mode=="timed":
            assert replay.use
        else:
            hit = new["grades"][0]
            if hit["hit"] and replay.revision is not None:
                assert replay.revision < hit["approach"][0]*60.
        row.update(writes=count+(len(commands) if mode=="rear" else 0))
    else:
        result = {"old":dict(grades=first["grades"])}
    row["options"] = result
    if recorded:
        assert recorded["use"]==mode
        assert recorded["old"]==first["grades"]
        assert recorded["new"]==result.get("new",first)["grades"]
    return row


def run():
    from . import reverse_trials
    from scripts.experimental import tt29_rally_physics as physics
    files = {Path(__file__),Path(shadow.__file__),Path(reverse_trials.__file__),Path(physics.__file__),
             Path(support.__file__)}
    lock = read(support.LOCK,files)
    assigned = {r["key"]:r for r in lock["choices"]}
    acquired = read(PRACTICE,files)
    seen = {r["key"] for r in acquired["rows"]}
    skill = actor.load(files)
    prior = live.load(files)
    assert skill.fence==lock["limit"]
    rows,counts = [],{}
    with match.native(files) as court:
        for name,groups in (("development",DEVELOP),("later",CHECK)):
            count = 0
            for case,prep in stage.source(groups,files,seen):
                count += 1
                prior_record = assigned.pop(case[0]["key"],None)
                row = check(court,skill,prior,case,prep,prior_record)
                if row is None:
                    continue
                if name=="development":
                    assert prior_record is not None
                rows.append(dict(group=name,**row))
                if not len(rows)%50:
                    print(name,len(rows),row["index"],sum(x["mode"]!="old" for x in rows),
                          sum(int(x["options"].get("new",x["options"]["old"])["grades"][0]["win"])
                        -int(x["won"]) for x in rows),round(process_time(),2),flush=True)
            assert not assigned
            counts[name] = count
            print(name,count,len(rows),round(process_time(),2),flush=True)
        checks = court.checks
    write(OUT,files,rows=rows,counts=counts,checks=checks,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(9000)
    run()
