"""CL1266. Test sensor compatibility as a cue to remember earlier camera fits."""
from copy import deepcopy
import csv
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import median
import subprocess
from time import process_time

import numpy as np
from . import sensor_recall as model,camera_context_score as old,arm_profile as arm
from .camera_context_score import source

ROOT = Path('artifacts/cl1266_sensor_recall')


def attach(marks,radii,tape):
    for m,r in zip(marks,radii,strict=True):
        # Withhold the current write. All scoring inputs come from past
        # writes and readings through the current read.
        history = tuple((t,u if t<m.read-1.e-8 else None,q) for t,u,q in tape[:3] if t<=m.read+1.e-8)
        yield model.Mark(m.frame,m.read,m.gap,m.dx,r,history)


def simulated(path,role):
    with gzip.open(path) as f:
        rows = json.load(f)
    for r in rows:
        if r['role']!=role or r['offer']>=8:
            continue
        marks = source.data.sim_marks(r['detections'])
        if not marks:
            yield str(r['seed']),[]
            continue
        held = []
        for d in r['detections']:
            if d['gate']['verified']:
                start = d['gate']['read']
                break
            if len(held)<5:
                if d['ball'] and d['face']:
                    held.append(d['ball'][2])
                else:
                    held.clear()
        scale = median(held)
        radii = [d['ball'][2]/scale if d['ball'] else None for d in r['detections']
                 if d['gate']['read']>=start]
        ticks = [t for t in r['trace'] if t['obs']['now']>=start-1.e-8]
        assert ticks[0]['started'] and abs(ticks[0]['obs']['now']-start)<1.e-8
        zero = np.array(ticks[0]['encoder'])
        tape = [(i*1000/30,np.subtract(t['issued'][1:4],r['prefix']['origin'][1:4]),
                 np.subtract(t['encoder'],zero)) for i,t in enumerate(ticks)]
        yield str(r['seed']),list(attach(marks,radii,tape))


def recorded(raw,body):
    records = dict(arm.logs.read(StringIO(body)))
    ratios = {}
    for row in csv.DictReader(StringIO(raw)):
        v = row['ball_radius_ratio']
        ratios.setdefault(row['id'],[]).append(float(v) if v else None)
    for key,marks in model.vision.read(StringIO(raw)):
        tape = records[key]
        assert all(m.read<0 or m.read in {t[0] for t in tape} for m in marks)
        yield key,list(attach(marks,ratios[key],tape))


def fit(weights,training):
    player = model.Learner(weights,dict.fromkeys(model.KEYS,1.),'either')
    features = []
    for _,marks in training:
        player.start()
        for m in marks:
            pred,_ = player.observe(m)
            if pred:
                features.append(pred['signature'])
                break
    return {k:float(np.percentile([x[k] for x in features if x[k] is not None],95)) for k in model.KEYS}


def replay(history,ref,players):
    copies = {k:list(model.vision.replay(history,p)) for k,p in players.items()}
    rows = []
    for i,r in enumerate(ref):
        for v in copies.values():
            assert v[i]['id']==r['id'] and len(v[i]['rows'])==len(r['rows'])
        for j,t in enumerate(r['rows']):
            pred = dict(uninterrupted=t['pred']['online'],reset=t['pred']['reset'],frozen=t['pred']['frozen'])
            mass = {}
            for k,v in copies.items():
                a = v[i]['rows'][j]
                assert all(a[f]==t[f] for f in ('frame','at','target','received'))
                pred[k] = a['pred']['online']
                if 'novel' in a:
                    mass[k] = int(a['novel'])
            rows.append(dict(id=r['id'],i=i,at=t['at'],frame=t['frame'],target=t['target'],pred=pred,mass=mass,
                             signature=copies['either'][i]['rows'][j]['signature']))
    return rows


def main():
    start = process_time()
    parent = source.ROOT/'results.json'
    d = json.loads(parent.read_text())
    raw = subprocess.check_output(['git','show',d['source']])
    assert sha256(raw).hexdigest()==d['sha256']
    body = arm.logs.recorded()
    desk = list(recorded(raw.decode('utf-8-sig'),body))
    weights = np.array(json.loads(model.vision.WEIGHTS.read_text())['weights'])
    training = [r for g in range(4) for r in simulated(source.SOURCE/f'part-{g}.json.gz','online')]
    threshold = fit(weights,training)
    def initial():
        parts = {k:model.Learner(weights,threshold,k) for k in (*model.KEYS,'either')}
        for k in ('appearance','response','either'):
            for change,scale,quantum in [('small',.95,None),('large',1.05,None),('coarse',1.,.1)]:
                if (k=='appearance' and quantum) or (k=='response' and not quantum):
                    continue
                parts[k+'_'+change] = model.Learner(weights,threshold,k,scale,quantum)
        return dict(single=model.vision.Learner(weights),**parts)
    players = initial()
    records = d['records']
    physical = replay(desk,records['desk'],players)
    assert all(r['pred']['single']==r['pred']['uninterrupted'] for r in physical)
    mid = initial()
    replay(desk[:4],records['desk'][:4],mid)
    back,second = [],[]
    for g in range(4):
        sim = list(simulated(source.PANEL/f'part-{g}.json.gz','balanced'))
        ref = records['sim'][8*g:8*g+8]
        back.extend(dict(r,room=g) for r in replay(sim,ref,deepcopy(players)))
        temp = deepcopy(mid)
        replay(sim,ref,temp)
        second.extend(dict(r,room=g) for r in replay(desk[4:],records['desk'][4:],temp))
    stats = dict(desk=old.score([r for r in physical if r['i']]),
                 first=old.score([r for r in back if not r['i']]),later=old.score([r for r in back if r['i']]),
                 second=old.score(second),each=[old.score([r for r in second if r['room']==g]) for g in range(4)])
    files = {parent,Path(__file__),Path(model.__file__),Path(old.__file__),ROOT/'PROTOCOL.md',arm.PRIOR,
             Path(arm.__file__),Path(arm.logs.__file__),Path(arm.__file__).with_name('cross_axis.py'),*map(Path,d['pins'])}
    result = dict(stats=stats,desk=physical,back=back,second=second,threshold=threshold,
                  body=arm.logs.SOURCE,digest=sha256(body.encode()).hexdigest(),
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files},
                  cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(threshold,result['cpu'])


if __name__=='__main__':
    main()
