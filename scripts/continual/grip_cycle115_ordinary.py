"""Privileged search at the original simulated drop height."""
from pathlib import Path
from time import process_time
from . import grip_cycle115_response as response
from .grip_cycle115_response import lab,delivery,ROOT

HISTORY=lab.panel.ROOT/"height-0.json.gz"
PLAN=ROOT/"ORDINARY.md"
OUT=ROOT/"ordinary.json.gz"


def main():
    t=process_time()
    history=delivery.read(HISTORY)
    assert history["pins"]==delivery.pins(map(Path,history["pins"]))
    rows=history["groups"]["carry"]
    files={PLAN,HISTORY,Path(__file__),Path(response.__file__),response.OUT,lab.CPP}
    groups={}
    for key in ("000","001","111"):
        choice=tuple(map(int,key))
        records=[]
        for i in range(8):
            p,k,_,model=lab.source.source(i,0)
            for j,x in enumerate(p):
                r=rows[i*8+j]
                if not r["active"]:
                    records.append(dict(i=i,j=j,active=False,all=[0,0],expiry=[0,0],lag=[0,0]))
                    continue
                records.append(dict(active=True,**response.search(x,k,model,choice,r)))
        groups[key]=records
        print(key,[sum(r["all"][0]>=n for r in records) for n in (1,2,3,4,8)],
              round(process_time()-t,2),flush=True)
    delivery.store(OUT,dict(groups=groups,cpu=process_time()-t,pins=delivery.pins(files)))


if __name__=="__main__":
    main()
