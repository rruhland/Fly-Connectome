"""CL629. Reissue every nominal action and measure transfer between launch sets."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import block_credit as job
from .block_credit import ROOT, ROLES, worker, digest, engine, test, cuts


def describe(rows):
    a = np.array([r['awards'] for r in rows],bool)
    opener = np.array([not r['leg'] for r in rows])
    base = a[:,0,0]
    def score(v):
        legal,stable = v[:,0],v.all(axis=1)
        return dict(legal=int(legal.sum()),stable=int(stable.sum()),
                    saves=int((legal&~base).sum()),lost=int((~legal&base).sum()),
                    stable_saves=int((stable&~base).sum()),openers=int((opener&legal).sum()),
                    lost_openers=int((opener&base&~legal).sum()))
    return {k:score(a[:,i]) for i,k in enumerate(ROLES)}


def passed(panels):
    return all(not d['trained']['lost_openers'] and all(
        d['trained'][key]>d[other][key] for key in ('legal','stable') for other in ('rolling','reverse'))
        for d in panels) and all(sum(d['trained']['legal']-d[other]['legal'] for d in panels)>0
                                 for other in ('mean','shuffle'))


def verify(row,case,train,limits,banks,source=None):
    s,p,tick,j,r,h = case
    key = np.r_[r['choice']['f'],r['choice']['key']]
    assert (row['id'],row['leg'],row['key'])==(p['card']['id'],j,key.tolist())
    tape = cuts.command(train,p,tick,r)
    depth = len(banks)
    if source is not None:
        assert (source['id'],source['leg'])==(row['id'],j)
        stop = round(key[2]*60)-job.WIDTH*depth
        segment = slice(stop-job.WIDTH,stop)
        probe = job.proposal(tape[segment],np.array(source['u'][4])[segment])
        np.testing.assert_array_equal(probe,row['probe'])
        players = [job.Actor(key,tape,banks,'trained',sign*probe) for sign in (0,1,-1)]
    else:
        players = [job.Actor(key,tape,[] if role=='rolling' else banks,role) for role in ROLES]
        np.testing.assert_array_equal(np.asarray(row['awards'])[:,0],np.asarray(row['side'])!=0)
    stride,lo,hi = limits
    for player,n,u,q in zip(players,row['steps'],row['u'],row['q'],strict=True):
        ref = s['ref'][:5].copy()
        np.testing.assert_array_equal(q[0],h['q'])
        for k in range(n):
            command = player(k,np.asarray(q[k]),ref)
            np.testing.assert_array_equal(command,u[k])
            ref = np.clip(ref+stride*command,lo,hi)
        if source is not None:
            np.testing.assert_array_equal(player.inputs[depth],row['x'])
    return sum(row['steps'])


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__),Path(job.__file__),engine.motor.BANK}
    def load(name):
        path = ROOT/name
        files.add(path)
        data = worker._read(path)
        assert all(digest(k)==v for k,v in data['pins'].items())
        return data
    limits = engine.motor.Motor(False).limits[:,:5]
    train = worker.training(files)
    data = load('train.json.gz')
    cpu = data['cpu']
    cases = [v for i in range(4) for v in cuts.cases(i,files)]
    archive = [v for i in range(4) for v in job.archive(i,files)]
    stats,banks,rows = [],[],[]
    cycles = branches = 0
    for stage in data['stages']:
        for row,case,source in zip(stage,cases,archive,strict=True):
            cycles += verify(row,case,train,limits,banks,source)
        banks.append(job.Memory(stage,len(banks)))
        y = np.array([job.label(r['legal']) for r in stage])
        stats.append(dict(legal=np.sum([r['legal'] for r in stage],axis=0).tolist(),
                          plus=int((y==1).sum()),minus=int((y==-1).sum())))
        branches += 3*len(stage)
    assert len(banks)==3 and branches==837 and stats[0]['legal'][0]==69
    for slot in range(4):
        data = load(f'case-{slot}.json.gz')
        cpu += data['cpu']
        for row,case in zip(data['rows'],test.cases(slot,files),strict=True):
            assert row['slot']==slot
            cycles += verify(row,case,train,limits,banks)
            branches += len(ROLES)+2*int(np.array(row['awards'])[:,0].sum())
            u = np.asarray(row['u'])
            end = min(min(row['steps']),round(row['key'][2]*60))
            moved = np.max(abs(u[:,:end]-u[0,:end]),axis=(1,2))
            rows.append(dict(**{k:v for k,v in row.items() if k not in ('q','u')},moved=moved.tolist()))
    panels = []
    for i,(n,legal) in enumerate(((122,98),(66,42))):
        part = [v for v in rows if v['slot']//2==i]
        assert len(part)==n and len({r['id'] for r in part})==24
        score = describe(part)
        assert score['rolling']['legal']==legal
        panels.append(score)
    print(stats,panels,passed(panels),cycles,branches)
    worker._write(ROOT/'results.json',dict(practice=stats,rows=rows,panels=panels,passed=passed(panels),
        cycles=cycles,branches=branches,cpu=cpu+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()
