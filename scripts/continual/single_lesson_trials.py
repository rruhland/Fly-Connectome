"""CL370. Counterfactual second shots after an observed prior stroke."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
import numpy as np
from . import single_lesson as job
from .single_lesson import ROOT,ANGLES,BANK,ROLES,source,actor,data,_read,_write,digest

old = data.trial.old


def load(path,files):
    files.add(path)
    d = _read(path)
    assert all(digest(k)==v for k,v in d['pins'].items())
    return d


def messages(arm,slot,files):
    bank = load(BANK,files)
    shift = old.load_shift()
    player = actor.Player(arm,'imitate')
    prior = load(ROOT/f'live-{slot}.json.gz',files)
    rows = prior['rows']
    notes = [job.lesson(player,shift,np.asarray(bank['matrix']),row) for row in rows]
    return rows,notes,prior


def cases(arm,target,files):
    player = actor.Player(arm,'imitate')
    rows,own,prior = messages(arm,target,files)
    groups = {target:(rows,own)}
    if target==0:
        for j in (1,2):
            groups[j] = messages(arm,j,files)[:2]
    with np.load(ROOT/f'cuts-{target}.npz') as archive:
        for i,row in enumerate(rows):
            s = {k:archive[k][i] for k in archive.files}
            assert row['id']!=rows[i-1]['id']
            if i==0:
                controls = job.options(player,row,dict(z=[0.]*10,angle=0.),ANGLES[target])[:1]
                yield i,s,row,controls,[]
                continue
            controls,metadata = [],[]
            for j,(donors,notes) in groups.items():
                donor,msg = donors[i-1],notes[i-1]
                assert donor['id']==rows[i-1]['id']
                controls.append(job.options(player,row,msg,ANGLES[target]))
                metadata.append(dict(source=j,id=donor['id'],hit=donor['hit'],side=donor['side'],lesson=msg))
            yield i,s,row,np.concatenate(controls),metadata


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    from scripts.experimental import tt2161_face_audit as face,tt19_so101 as robot
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),actor.BANK,body.MODEL,old.motor.BANK,
             old.forecast.optics.gap.DATA,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(o.__file__) for o in (job,source,actor,actor.policy,actor.policy.servo,data,
            data.optical,data.optical.sensor,data.trial,job.geometry,old,old.forecast,old.forecast.optics,
            old.access,old.access.stand,old.native,old.native.source,old.native.advance,old.native.advance.a,
            old.half_table,source.blade,robot,t,t.A,long,body,face))
    arm = body.Arm()
    examples = list(cases(arm,slot,files))
    with patch.object(robot,'_BLADE_TWIST',robot._BLADE_TWIST+ANGLES[slot]):
        a,hand,sim,stock,guard = old.access.setup(t,core,np.zeros(3))
    settings = source.blade.check_model(a.model,ANGLES[slot])
    assert settings==source.blade.check_model(sim.model,ANGLES[slot])
    assert settings==_read(ROOT/f'live-{slot}.json.gz')['settings']
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for i,s,r,u,metadata in examples:
                old.access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False)
                assert abs(u).max()<=.8
                unique,ix = np.unique(u,axis=0,return_inverse=True)
                with old.native.source.surface(a,sim,old.LEVELS['regular']):
                    out = old.native.branch(t,long,a,sim,hand,s,14,unique)
                values = old.measure(out,face)
                outcomes = [values[k] for k in ix.ravel()]
                assert (r['hit'],r['side'])==(outcomes[0]['hit'],outcomes[0]['side']),(slot,i,r['side'],outcomes[0])
                branches = len(unique)+2*sum(bool(b['side']) for b in values)
                groups = [dict(**m,results=dict(zip(ROLES,outcomes[j*len(ROLES):(j+1)*len(ROLES)],strict=True)))
                          for j,m in enumerate(metadata)]
                rows.append(dict(index=i,id=r['id'],target=slot,sign=r['req']['sign'],branches=branches,
                                 groups=groups,original=outcomes[0],u=unique.tolist(),ix=ix.ravel().tolist()))
                print(slot,i,branches,flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'trial-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
