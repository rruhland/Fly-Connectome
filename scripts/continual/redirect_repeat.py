"""CL306. Reuse the exact assisted CL305 code outside the pilot."""
from pathlib import Path
import os
import sys
from time import process_time
import numpy as np
from . import steering_time_trials as job,flight_goals as goals
from .steering_time_trials import policy,OPTIONS,base,m,drop,tool,flight,digest,_read,_write

ROOT = Path('artifacts/cl306_redirect_repeat')
ACTIVE = tuple((i,k,s) for i,(k,s) in enumerate(OPTIONS) if not k.startswith('terminal'))
ROLES = tuple(k for k in policy.ROLES if not k.startswith('terminal'))


def train():
    start = process_time()
    path = base.ROOT/'setting-0.json'
    files = {path,ROOT/'PROTOCOL.md',Path(__file__),Path(flight.__file__),Path(goals.__file__),Path(drop.optical.__file__)}
    ids = {r['launch'] for r in _read(path)['rows']}
    coef,info = flight.learn(ids,files)
    np.testing.assert_equal(len(ids),40)
    _write(ROOT/'model.json',dict(excluded=sorted(ids),coef=coef['learned'].tolist(),practice=info,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


def moves(arm,player,h,offset,coef):
    source = m.setup(player,h)
    p = flight.initial(player,h)
    targets = {s:{'constant':goals.goal(p,s,'constant'),'learned':goals.goal(p,s,coef),
               'gravity':goals.goal(p,s,'gravity')} for s in (-1,1)}
    commands,_ = policy.alternatives(arm,player,h,offset,targets,source)
    return commands[[j for j,_,_ in ACTIVE]],source[1]


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as kine
    start = process_time()
    prior = m.ROOT/f'case-{slot}.json.gz'
    model = ROOT/'model.json'
    param = _read(model)
    assert all(digest(k)==v for k,v in param['pins'].items())
    coef = np.array(param['coef'])
    files = {ROOT/'PROTOCOL.md',Path(__file__),prior,model,kine.MODEL,base.motor.BANK,drop.optical.DATA,
             Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(f.__file__) for f in (t,t.A,long,policy,m,base,base.source,base.motor,base.motor.cam,
        base.motor.path,base.access,base.timing.native,base.timing.advance,base.timing.advance.a,
        tool,tool.half_table,drop,kine,flight,goals,job))
    data = list(base.source.inputs(files))
    assert sorted(r['launch'] for _,_,r,_,_ in data)==param['excluded']
    with np.load(drop.optical.DATA) as z:
        assert not set(z['launch'][z['a']==3])&set(param['excluded'])
    pilot = {r['launch'] for r in _read(prior)['rows']}
    arm,player = kine.Arm(),base.motor.Motor(False)
    offset = drop.learn(arm,slot)[0]['all']
    core = sorted(os.sched_getaffinity(0))[slot]
    a,body,sim,stock,guard,_ = tool.setup(t,core,drop.table.ANGLES[slot]/tool.STEP,files)
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for panel,s,r,_,_ in data:
                if r['launch'] in pilot:
                    continue
                h = r['h']
                u,begin = moves(arm,player,h,offset,coef)
                assert abs(u).max()<=.80000001
                unique,idx = np.unique(u,axis=0,return_inverse=True)
                idx = idx.ravel()
                out = tool.grade(t,long,a,body,sim,guard,s,14,unique,False)
                assert out['valid']
                _,z = base.timing.native.execute(a,sim,long,body,s,14,unique)
                np.testing.assert_array_equal(z['approach'],out['approach'])
                labels = [out['award']]
                for dz in (-.001,.001):
                    args = (np.zeros_like(body.actor.gain),s['q'],s['prev'],s['ref'],body.limits[0])
                    c = long.P.cache._Cut(s['state'],bool(s['received']),args)
                    alt = t.A.shifted(a,c,dz)
                    _,y = base.timing.native.execute(a,sim,long,body,dict(s,state=alt.state),14,unique)
                    labels.append(tool.half_table.outcome(y['legal'].astype(bool),y['landing']))
                trials = [dict(key=k,sign=sign,sides=[int(v[j]) for v in labels],
                             hit=bool(out['approach'][j,18]==1),u=u[i].tolist())
                          for i,((_,k,sign),j) in enumerate(zip(ACTIVE,idx,strict=True))]
                rows.append(dict(launch=r['launch'],h=h,panel=panel,start=begin,branches=len(unique)*3,trials=trials))
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    if sys.argv[1]=='train':
        train()
    else:
        run(int(sys.argv[1]))
