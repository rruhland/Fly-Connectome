"""CL743. Predictions use public records only. Exact replay stays in this evaluator."""
import json
from hashlib import sha256
from pathlib import Path
import subprocess
from time import process_time

import numpy as np
from . import first_repeat, joint_moments, exposure_play as play
from .blade_evidence import public

ROOT=Path('artifacts/cl743_face_response')
METHODS=('online','pool','frozen','reset','encoder','broken')


def sources():
    data={}
    hashes={}
    for s,role in ((first_repeat,'early'),(joint_moments,'online')):
        expected=json.loads((s.ROOT/'results.json').read_text())['hashes']
        for i in range(4):
            p=s.ROOT/f'part-{i}.json.gz'
            hashes[str(p)]=sha256(p.read_bytes()).hexdigest()
            assert hashes[str(p)]==expected[str(p)]
            for r in play.read(p):
                if r['role']==role:
                    data[r['seed'],r['flex'],r['sign']]=r
    return data,hashes


def order(data,history):
    seq=[]
    for j in range(16):
        seed=(73601 if j<8 else 73901)+j%8
        sign=(0,0,1,-1)[history] if j<8 else joint_moments.conditions(j-8)[2]
        flex=bool(history%2) ^ (history>=2 and (j//4)%2==1)
        seq.append(data[seed,flex,sign])
    return seq


def truth(row,step):
    world=play.desk.World(first_repeat.rig_for(row['mode'],row['flex'])[0],row['seed'],'drop')
    if row['swap']:
        world.flex.omega*=1.27
    y=[]
    init=dict(sign=row['sign'],swap=row['swap'])
    for j,r in enumerate(row['trace']):
        out=step(init if not j else None,r['issued'])
        assert r['measured']==out['measured']
        z=world.rig.face(world.frames[-1])[2]
        world.advance(r['i'],out['steps'])
        y.append((world.rig.face(world.frames[-1])[2]-z)*30000)
    assert row['contacts']==world.hits and row['end']==world.end
    return y


def replay():
    data,hashes=sources()
    start=process_time()
    with play.engine('crossing_room') as step:
        labels={str(key):truth(r,step) for key,r in data.items()}
    play.save(ROOT/'labels.json.gz',dict(labels=labels,hashes=hashes))
    print('Replay CPU',process_time()-start)


def packets(row):
    reads,marks=public(row)
    out=[]
    i=0
    for r,t in zip(reads,row['trace'],strict=True):
        now=r['time']
        frames=[]
        while i<len(marks) and marks[i]['read']<=now:
            d=marks[i]
            assert d['read']==now and d['stamp']+.009<=now
            frames.append([d['stamp'],d['face']])
            i+=1
        out.append(dict(now=now,q=r['q'].tolist(),u=t['issued'][1:4],frames=frames))
    assert i==len(marks)
    return out


def predict(bouts,script='face_response'):
    return json.loads(subprocess.check_output(['node','scripts/continual/'+script+'.cjs'],
                                              input=json.dumps(bouts,allow_nan=False),text=True))


def details(row,forecasts,values):
    start=next((i for i,t in enumerate(row['trace']) if any(t['issued'][1:4])),None)
    record=dict(seed=row['seed'],mode=row['mode'],flex=row['flex'],sign=row['sign'],start=start)
    if start is None:
        return record
    assert len(forecasts)==len(values)==len(row['trace'])
    for k in METHODS:
        pred=np.array([p[k] for p in forecasts])
        error=abs(pred[start:]-np.array(values[start:]))
        def impact(h):
            j=int(np.ceil(h['time']*30-1.e-9))+14
            return float(abs(pred[j]-h['speed']*1000))
        record[k]=dict(early=float(error[:6].mean()),full=float(error.mean()),curve=error[:6].tolist(),
                       hits=[impact(h) for h in row['contacts'][1:3]])
    return record


def score(records):
    def mean(rows,k,column):
        return float(np.mean([np.mean(r[k][column]) for r in rows]))
    def group(rows):
        return {k:[mean(rows,k,col) for col in ('early','full','hits')] for k in METHODS}
    valid=[r for r in records if r['start'] is not None]
    later=[r for r in valid if r['index']>0]
    sets=dict(all=valid,later=later,first=[r for r in valid if not r['index']],
              stable=[r for r in later if r['history']<2],mixed=[r for r in later if r['history']>=2],
              changed=[r for r in later if r['history']>=2 and r['index']%4==0])
    for name in ('flex','mode'):
        for value in sorted({r[name] for r in later}):
            sets[f'{name}_{value}']=[r for r in later if r[name]==value]
    panels={key:group(g) for key,g in sets.items()}
    comparisons={}
    base=panels['later']
    for k in METHODS[1:]:
        deltas=[sum(r[k]['early']-r['online']['early'] for r in later if r['seed']==s)
                for s in sorted({r['seed'] for r in later})]
        ratio=base['online'][0]/base[k][0]
        comparisons[k]=dict(by_seed=deltas,trim=sum(deltas)-max(deltas),ratio=ratio,
                            improved=sum(r['online']['early']<r[k]['early'] for r in later),
                            passed=ratio<=.9 and sum(deltas)>max(deltas))
    passed=(all(comparisons[k]['passed'] for k in ('reset','encoder','broken')) and
            base['online'][1]<base['frozen'][1] and base['online'][2]<=base['encoder'][2])
    return dict(panels=panels,n={k:len(v) for k,v in sets.items()},comparisons=comparisons,passed=passed)


def run(script='face_response'):
    data,hashes=sources()
    labels=play.read(ROOT/'labels.json.gz')
    assert hashes==labels['hashes']
    results=[]
    for history in range(4):
        seq=order(data,history)
        series=predict(list(map(packets,seq)),script)
        for j,(row,v) in enumerate(zip(seq,series,strict=True)):
            key=str((row['seed'],row['flex'],row['sign']))
            detail=details(row,v,labels['labels'][key])
            results.append(dict(detail,history=history,index=j))
    return dict(score(results),records=results,hashes=hashes)


def report(data,root):
    for name,g in data['panels'].items():
        print(name,data['n'][name], {k:np.round(v,2).tolist() for k,v in g.items()})
    print({k:[v['ratio'],v['trim']] for k,v in data['comparisons'].items()},data['passed'])
    (root/'results.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    import sys
    if 'replay' in sys.argv:
        replay()
    else:
        t=process_time()
        report(run(),ROOT)
        print('CPU',process_time()-t)
