"""CL496. Prequential scoring of velocity and write transfer."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import optical_persistence as skill, deferred_read as motor, transfer_audit as audit
from .snapshot_replay import digest

ROOT = Path('artifacts/cl496_persistence')
WARM = Path('artifacts/cl405_experience_attention/fixed/live-1.json.gz')
HELD = Path('artifacts/cl486_live_revision/online/live-0.json.gz')


def collection(path):
    data = json.load(gzip.open(path))
    assert all(digest(Path(f))==v for f,v in data['pins'].items())
    return data['games']


def table(games,stream):
    blocks = []
    for g in games:
        errors = []
        for p in g['points']:
            stream.clear()
            for _,x,*_ in p['obs'][::2]:
                _,err = stream.observe(x)
                if err is not None:
                    errors.append(err)
        blocks.append(errors)
    return blocks


def warm():
    prior = skill.Trust()
    table(collection(WARM),skill.Stream(prior,'online'))
    return prior


def start(role,prior):
    return skill.Stream(deepcopy(prior) if role in ('online','frozen') else skill.Trust(),role)


def stats(e):
    if not len(e):
        return dict(n=0,mae=None)
    errors = np.asarray(e)
    return dict(n=len(e),mae=float(errors.mean()),axes=errors.mean(axis=0).tolist())


def drop(data,stream):
    step = motor.Deferred(motor.study.build('online',None,None)).step
    r = data['record']
    errors,changes = [],[]
    for i,((x,q,*_),u) in enumerate(zip(r['history'],r['tape']['actions'],strict=True)):
        if i%2==0:
            x,err = stream.observe(x)
            if err is not None:
                errors.append(err)
        assert not i%2 or x is None
        out = step(x,np.asarray(q))
        if not np.array_equal(out,u[:5]):
            changes.append(i)
    return dict(all=stats(errors),first=stats(errors[:10]),later=stats(errors[10:]),
                first_change=changes[0] if changes else None,changed=len(changes))


def report():
    from . import impact_readout
    begin = process_time()
    files = {Path(m.__file__) for m in (skill,motor,motor.study,audit,impact_readout,
             motor.study.interface,motor.study.snapshot,motor.study.snapshot.reciprocal)}
    files.update([Path(__file__),ROOT/'PROTOCOL.md',WARM,HELD,motor.study.snapshot.ROOT/'table.npz'])
    prior = warm()
    games = collection(HELD)
    def launches(records):
        return {p['card']['id'] for g in records for p in g['points']}
    assert launches(games).isdisjoint(launches(collection(WARM)))
    out = {}
    for k in skill.MODES:
        stream = start(k,prior)
        blocks = table(games,stream)
        e = sum(blocks,[])
        out[k] = dict(all=stats(e),first=stats(e[:10]),later=stats(e[10:]),
                      halves=[stats(sum(blocks[i:i+12],[])) for i in (0,12)])
        print('table',k,out[k]['all'],[round(s['mae'],4) for s in out[k]['halves']],flush=True)
    drops = []
    for i in range(2):
        src = motor.ROOT/f'online-{i}.json.gz'
        files.add(src)
        data,_ = audit.load(src)
        rows = {k:drop(data,start(k,prior)) for k in ('raw',*[m for m in skill.MODES if m!='raw'])}
        assert rows['raw']['changed']==0
        drops.append(rows)
        for k,r in rows.items():
            print(i,k,round(r['all']['mae'],5),round(r['first']['mae'],5),r['first_change'],r['changed'])
    def beats(case,k):
        return case['online']['all']['mae']<case[k]['all']['mae']
    shared = all(beats(case,k) for case in (out,*drops) for k in ('raw','half'))
    learned = all(beats(case,k) for case in drops for k in ('cold','frozen'))
    result = dict(table=out,drops=drops,n=prior.n,coef=np.linalg.solve(prior.gram,prior.cross).tolist(),
                  shared=shared,ongoing=learned,cpu=process_time()-begin,
                  pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print(prior.n,shared,learned,result['cpu'])


if __name__=='__main__':
    report()
