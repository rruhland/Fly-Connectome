"""CL746. Extend CL745 with unchanged start memories and longer observation."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
from . import face_policy as study, exposure_play as play

ROOT=Path('artifacts/cl746_long_offer')
LAST=120
FIRST=46


def long_trial(original=None):
    def trial(seed,role,mode,flexible,model,step,*,gate_type,frequency):
        rig,sensor=study.old.rig_for(mode,flexible)
        world=play.desk.World(rig,seed,'drop')
        world.flex.omega*=frequency
        # An already expired prefix cannot resume. It needs no new images.
        assert original is None or not original['trace'][-1]['stopped']
        image=play.Images(rig,sensor,seed,model)
        gate,observer=gate_type(),play.desk.Vision()
        trace,detections=[],[]
        stopped=False
        for i in range(-15,LAST+1):
            now=i/30
            samples=[]
            if not stopped:
                for row,wrist in image.read(now,world.sample):
                    hand=wrist['ball'] if wrist and now-wrist['stamp']<=.068 else None
                    grant=gate.observe(row,wrist,now)
                    p=observer.observe(row,hand)
                    samples.append(dict(t=row['stamp']+.5,y=p['y'],z=p['z'],vz=p['vz']) if p else None)
                    detections.append(dict(gate=grant,ball=row['ball'],wrist=wrist,face=row['face']))
            obs=dict(samples=samples,allowed=gate.allowed)
            out=step(role if i==-15 else None,obs)
            world.advance(i,out.pop('steps'))
            trace.append(dict(i=i,obs=obs,**out))
            stopped=out['stopped']
            if original is not None and i==FIRST-1:
                assert world.hits==original['contacts'] and world.end==original['end']
        return dict(trace=trace,contacts=world.hits,end=world.end,detections=detections)
    return trial


def fixed_prefix(row,engine,memory):
    step=study.exchange(engine,row,memory)
    world=play.desk.World(study.old.rig_for(row['mode'],row['flex'])[0],row['seed'],'drop')
    world.flex.omega*=1.27 if row['swap'] else 1.
    trace=[]
    for t in row['trace']:
        out=step(row['role'] if not trace else None,t['obs'])
        world.advance(t['i'],out.pop('steps'))
        assert all(t[k]==v for k,v in out.items())
        trace.append(t)
    assert trace[-1]['stopped'] and world.hits==row['contacts'] and world.end==row['end']
    for i in range(FIRST,LAST+1):
        obs=dict(samples=[],allowed=True,now=i/30,frames=[],drift=trace[-1]['obs']['drift'])
        out=step(None,obs)
        world.advance(i,out.pop('steps'))
        assert out['stopped'] and out['issued']==trace[-1]['issued']
        trace.append(dict(i=i,obs=obs,**out))
    return dict(trace=trace,detections=row['detections'],end=world.end,contacts=world.hits)


def source(i):
    path=study.ROOT/f'part-{i}.json.gz'
    assert sha256(path.read_bytes()).hexdigest()==json.loads((study.ROOT/'results.json').read_text())['hashes'][str(path)]
    return play.read(path)


def run(i):
    import cv2
    cv2.setNumThreads(1)
    model=play.desk.residual.fit(play.desk.residual.pairs()[:4],False)
    start=process_time()
    tails=[]
    memory={}
    with play.engine('face_policy') as engine:
        for j,r in enumerate(source(i)):
            role=r['role']
            key=study.conditions(i,j//len(study.ROLES))
            if r['trace'][-1]['stopped']:
                row=fixed_prefix(r,engine,memory.get(role))
            else:
                with patch.object(play,'trial',long_trial(r)):
                    row=study.offer(key,role,model,engine,memory.get(role))
            n,m=len(r['trace']),len(r['detections'])
            # Detection packets may contain tuples when first constructed.
            assert json.loads(json.dumps(row['trace'][:n]))==r['trace']
            assert json.loads(json.dumps(row['detections'][:m]))==r['detections']
            tails.append(dict(seed=r['seed'],role=role,trace=row['trace'][n:],
                              detections=row['detections'][m:],end=row['end'],contacts=row['contacts']))
            memory[role]=r['memory']
            print(r['seed'],role,r['end'],row['end'],len(r['contacts']),len(row['contacts']),flush=True)
    play.save(ROOT/f'part-{i}.json.gz',tails)
    print('CPU',process_time()-start)


if __name__=='__main__':
    run(int(sys.argv[1]))
