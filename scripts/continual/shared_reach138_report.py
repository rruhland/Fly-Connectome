"""Read-only inspection of geometry stress tests."""
from .shared_reach138_cases import ROOT
import json,gzip
import numpy as np
def run():
    data=json.load(gzip.open(ROOT/'geometry.json.gz'))["rows"]
    side=[{r["key"]:r for r in data if r["front"]==f} for f in (0,1)]
    records=[]
    for k,r in side[0].items():
        f=side[1][k]
        flags=np.array([[int(t["legal"]) for t in h["options"]] if not h["fault"] else [0]*6 for h in (r,f)])
        if flags[0,-1]==0 or flags[0,1]==0:
            i=r["index"]; old=int(r["won"])
            s=' '.join(''.join(map(str,a)) for a in flags)
            print(i[2],i[-1],r["branch"],old,s,np.array(r['truth']).round(2),np.array(r['early']).round(2)[[0,1,5]],flush=True)
        records.append(flags)
    wins=np.array(records)
    print("best geometry",wins.max(1).sum(0),"combinations",wins[:,:,:2].max((1,2)).sum(),wins[:,:,4:].max((1,2)).sum(),flush=True)
if __name__=="__main__":
    run()
