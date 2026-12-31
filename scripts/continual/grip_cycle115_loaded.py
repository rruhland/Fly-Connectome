"""Responsive projected CL2111 under a loaded moving gripper, followed by diagnosis."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import grip_cycle115_response as response, grip_cycle115_public as public
from .grip_cycle115_response import lab,rig,delivery,ROOT
from .grip_cycle115_optics import PLAN
from .grip_cycle115_public import audit


def responsive(choice,w,params):
    original=rig.Court.__init__
    def build(world,*args,**kw):
        original(world,*args,**kw)
        assert not world.pre[:,:,lab.c.FLEX].any() and world.kind==3
        world.lib=response.library(False)
        world.lib.change115(*choice)
    with patch.object(rig.Court,"__init__",build):
        return public.run("desk_pitch",w,params)


def search(choice,rows):
    out=[]
    for i in range(8):
        p,k,_,model=lab.source.source(i,160)
        for j,x in enumerate(p):
            r=rows[i*8+j]
            d=response.replay(x,k,model,choice,np.array(r["command"]))
            assert lab.powers(d[:,:r["end"]])==[r["combined"],r["combined50"]]
            if not r["active"] or d[0,r["start"]-1,-1,lab.c.NUMBER]!=1.:
                out.append(dict(all=[0,0],expiry=[0,0],lag=[0,0],skipped=True,i=i,j=j))
            else:
                out.append(response.search(x,k,model,choice,r))
    return out


def main():
    start=process_time()
    w=public.screen.load()[0]
    params=public.fast.base.app.weights()[1]
    earlier=lab.origins()
    files={Path(__file__),Path(public.__file__),Path(response.__file__),Path(audit.__file__),
           PLAN,lab.HISTORY,lab.CPP,*lab.panel.fileset(),*rig.sources()}
    for choice in ((0,0,0),(0,0,1)):
        key="".join(map(str,choice))
        g=responsive(choice,w,params)
        n=audit.redo(g,w,None,params,range(8))
        trial=audit.detail(g,dict(earlier=earlier),n)
        rows=search(choice,g["carry"])
        summary=[sum(r["all"][0]>=k for r in rows) for k in (1,2,3,4,8)]
        print(key,summary,round(process_time()-start,3),flush=True)
        delivery.store(ROOT/("loaded-"+key+".json.gz"),dict(groups=g,detail=trial,
          diagnostics=rows,cpu=process_time()-start,pins=delivery.pins(files)))


if __name__=="__main__":
    main()
