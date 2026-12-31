"""CL2101. Reissue every command with current public observations only."""
from copy import deepcopy
from pathlib import Path
import numpy as np
from . import rally_pressure01_develop as study
from .rally_pressure01_develop import fit,stage,score,save,checked


def verify(src,dest,build,*,extra=()):
    files={Path(__file__),*extra}
    data=checked(src,files)
    body,maps,lag,student=study.prepare(files)
    assert not data["activated"]
    limits=np.array(data["limits"])
    step,low,high=limits
    rows=iter(data["rows"])
    checks=[]
    for panel in data["panels"]:
        memory=deepcopy(maps)
        windows=updates=commands=changes=corrected=0
        for meta,p,_,tape,obs in stage.stream(panel,files):
            r=next(rows)
            assert r["index"]==meta["index"]
            assert r["before"]=={str(k):len(m.keys) for k,m in memory.items()}
            for name,mode in data["roles"].items():
                bank=maps if name.endswith("_fixed") else memory
                player=build(body,bank,student,limits,lag,p["f"],mode)
                issued=[]
                reference=np.asarray(obs[0][3])[:5]
                for k,u in enumerate(tape):
                    if player.info is None and k>=len(p["x"]):
                        answer=u
                    else:
                        if player.info is None:
                            q=np.asarray(obs[k][2])
                            camera=obs[k][1]
                            np.testing.assert_allclose(reference,obs[k][3][:5],atol=1.e-8,rtol=0.)
                        else:
                            camera=None
                            q=np.full(5,np.nan)
                            u=np.full(5,np.nan)
                        answer=player.step(camera,q,reference,u)
                    issued.append(answer)
                    reference=np.clip(reference+step*answer,low,high)
                expect=r["issued"][name]
                assert (player.info is None)==(expect is None)
                if expect is not None:
                    changes+=1
                    assert player.info["at"]==expect["at"]
                    for key in ("risk","goal","f"):
                        np.testing.assert_allclose(player.info[key],expect[key],atol=1.e-8,rtol=0.)
                result=score.value(r,name)
                n=min(len(result["q"]),46)
                if expect is not None and result["grades"][0]["hit"]:
                    assert expect["at"] < result["grades"][0]["approach"][0]*60.
                np.testing.assert_allclose(issued[:n],result["tape"][:n],atol=1.e-8,rtol=0.)
                commands+=n
                corrected+=int(np.count_nonzero(np.any(abs(np.array(issued[:n])-tape[:n])>1.e-8,axis=1)))
            assert r["written"]==fit.learn(body,memory,p)
            updates+=int(r["written"])
            windows+=1
        checks.append(dict(panel=panel,windows=windows,updates=updates,commands=commands,
                           changes=changes,corrected=corrected,before=len(maps[8].keys),
                           after=len(memory[8].keys)))
    assert next(rows,None) is None
    save(dest,files,checks=checks)
    print(checks,flush=True)
