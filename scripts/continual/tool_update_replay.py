"""CL817. Compare face displacement estimates on identical CL814 commands."""
from hashlib import sha256
import json
from statistics import mean
from time import process_time
import numpy as np
from . import third_speed as speed, tool_update_score as audit

study=audit.study


def compare(row,filters):
    t=audit.scoring.TICK
    q=np.array([v['measured'][1:4] for v in row['trace']])
    z=(np.rint(q/t)*t-row['origin'][1:4])@(speed.LEVER*1000)
    frames=[(stamp,face) for v in row['trace'] for stamp,face in v['obs']['frames'] if face]
    center=np.median([x for _,x in frames[:5]],axis=0)
    read=np.array([(stamp+.50-.05)*30 for stamp,x in frames[5:]])
    height=np.array([(center[1]-x[1])*76/center[2] for stamp,x in frames[5:]])
    position=lambda j:np.interp(j,np.arange(len(z)),z)
    u=read[:,None]-np.arange(8)
    X=position(u)-position(u-1)
    moved=np.any(X,axis=1)
    errors={k:float(np.mean(np.abs((position(read)+X@np.mean(w,axis=0)-height)[moved])))
            for k,w in filters.items()} if moved.any() else None
    return dict(seed=row['seed'],marks=int(moved.sum()),mae=errors)


def grade(rows):
    data=[r['mae'] for r in rows if r['mae']]
    return dict(n=len(data),mae={k:mean(d[k] for d in data) for k in data[0]},
                improved=sum(d['update']<d['table'] for d in data))


def read():
    expected=json.loads((study.ROOT/'results.json').read_text())['hashes']
    for g in range(4):
        for p in (study.path(g),audit.base.path(g)):
            assert sha256(p.read_bytes()).hexdigest()==expected[str(p)]
        rs=iter(audit.sim.play.read(study.path(g)))
        for r in audit.sim.play.read(audit.base.path(g)):
            if r['role']!='carry':
                continue
            filters={'table':speed.BANK}
            for role in study.ROLES:
                x=next(rs)
                assert x['role']==role and x['seed']==r['seed']
                filters[role]=x['trace'][0]['filters']
            if r['level'] is not None:
                yield compare(r,filters)
        assert next(rs,None) is None


if __name__=='__main__':
    start=process_time()
    rows=list(read())
    d=dict(rows=rows,scores=grade(rows))
    (study.ROOT/'replay.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print(d['scores'],process_time()-start)
