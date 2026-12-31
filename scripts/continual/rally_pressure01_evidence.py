"""CL2101. Reissue the release package on observed histories, including cue overlap."""
from pathlib import Path
from copy import deepcopy
import sys
import numpy as np
from . import rally_pressure01_confirm as confirm,rally_pressure01_player as player
from .rally_pressure01_confirm import job,stage,ROOT,load,checked,save,score


def joined(data,other):
    active={tuple(r["index"]):r for r in other["rows"]}
    assert len(active)==len(other["rows"]) and other["checks"]==12*len(active)
    rows=deepcopy(data["rows"])
    both=[]
    for r in rows:
        source=active.pop(tuple(r["index"]),None)
        if source is not None:
            assert source["results"]["archive"]==r["results"]["archive"]
            if r["issued"]["carry"] is not None:
                both.append(r["index"])
            r["results"]["paid"]=source["results"]["paid"]
            r["roles"]["combined"]="paid"
            r["issued"]["combined"]=source["issued"]["paid"]
        else:
            r["roles"]["combined"]=r["roles"]["carry"]
            r["issued"]["combined"]=r["issued"]["carry"]
    assert not active
    return rows,both


def verify(skill,data,rows,files):
    current=iter(rows)
    limits=np.array(data["limits"])
    answer={}
    for panel in data["panels"]:
        counters={}
        states={k:player.Memory(skill,writes=k!="carry_fixed",
                mode="combined" if k=="combined" else "pooled") for k in ("carry","carry_fixed","combined")}
        for meta,p,_,tape,obs in stage.stream(panel,files):
            r=next(current)
            assert r["index"]==meta["index"]
            for name,m in states.items():
                w=player.Window(m,limits,p["f"])
                result=score.value(r,name)
                n=min(len(result["q"]),46)
                reference=p["ref"][0]
                commands=[]
                for k in range(n):
                    x=p["x"][k] if k<len(p["x"]) else None
                    if w.takeover or k<len(p["x"]):
                        cmd=w.step(x,result["q"][k],reference,tape[k])
                    else:
                        cmd=tape[k]
                    reference=np.clip(reference+limits[0]*cmd,*limits[1:])
                    commands.append(cmd)
                np.testing.assert_allclose(commands,result["tape"][:n],atol=1.e-7,rtol=0.)
                assert w.takeover==(r["roles"][name]!="archive")
                if name=="combined":
                    assert w.loaded==(r["roles"][name]=="paid")
                counter=counters.setdefault(name,dict(commands=0,changed=0,updates=0,windows=0,
                        activations=0,after_recovery=0,late_touches=[]))
                counter["commands"]+=n
                counter["windows"]+=1
                changed=np.any(np.abs(np.array(commands)-tape[:n])>1.e-7,axis=1)
                counter["changed"]+=int(sum(changed))
                counter["activations"]+=int(w.takeover)
                if len(p["x"])<len(obs):
                    counter["after_recovery"]+=int(sum(changed[len(p["x"]):]))
                    g=result["grades"][0]
                    if w.takeover and g["hit"] and g["approach"][0]*60.>=len(p["x"]):
                        counter["late_touches"].append(meta["index"])
                # A cut supplies its actual public history, never an imagined label.
                counter["updates"]+=int(m.observe(p))
        answer[panel]=counters
    assert next(current,None) is None
    return answer


def summarize(rows,role):
    groups={}
    for key,cond in {
        "all":lambda r:True,"early":lambda r:r["index"][2]==0 and r["index"][3]<=2,
        "first":lambda r:not r["index"][3],"later":lambda r:bool(r["index"][3]),
        "miss":lambda r:not r["hit"],"saved":lambda r:not r["won"] and score.earned(r,role),
        "activated":lambda r:r["roles"][role]!="archive",
        "prior_win":lambda r:r["won"] and r["roles"][role]!="archive",
        "prior_win_kept":lambda r:r["won"] and score.earned(r,role) and r["roles"][role]!="archive",
        "contact_fault":lambda r:r["hit"] and not r["won"],
    }.items():
        subset=[r for r in rows if cond(r)]
        if not subset:
            continue
        out=groups[key]=score.group(subset,role,detail=key in ("all","saved","prior_win_kept","activated"))
        if key in ("saved","prior_win","activated"):
            out["entries"]=[dict(index=r["index"],branch=r["branch"],won=r["won"],hit=r["hit"],
                    kept=score.earned(r,role),stable=score.earned(r,role,True),
                    before=score.velocity(score.grade(r,"archive")) if r["hit"] and r["won"] else None,
                    after=score.velocity(score.grade(r,role)) if score.earned(r,role) else None,
                    forward=[score.grade(r,k)["exit"][3] for k in ("archive",role)]) for r in subset]
    return groups


def run(path,alternate,dest):
    files={Path(__file__),Path(score.smooth.__file__)}
    data=checked(path,files)
    other=checked(alternate,files)
    checked(ROOT/"package.json",files)
    skill=player.load(files)
    rows,both=joined(data,other)
    reissue=verify(skill,data,rows,files)
    roles={name:summarize(rows,name) for name in ["archive","carry","carry_fixed","combined"]}
    detail={name:score.group(other["rows"],name,detail=True) for name in ["archive",*other["roles"]]}
    for name,d in roles.items():
        a=d["all"]
        print(name,a["wins"],a["stable"],a["shift"],a["overlap"])
    save(dest,files,overlapping_cues=both,roles=roles,load=detail,checks=reissue,
         nominal=data["checks"]+other["checks"],profiles=["speed","forward","aim_deg","loft_deg",
                                                             "landing_x","landing_y","radius_mm"])


if __name__=="__main__":
    if sys.argv[1]=="development":
        run(job.DEVELOP,load.PILOT,ROOT/"evidence-development.json")
    elif sys.argv[1]=="transfer":
        run(job.TRANSFER,confirm.OTHER,ROOT/"evidence-transfer.json")
    else:
        raise ValueError(sys.argv[1])
