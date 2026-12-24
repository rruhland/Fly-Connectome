"""CL976. Learn reversals of intent from already delivered public commands."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import math
import subprocess
from statistics import mean
from time import process_time
import numpy as np

from . import paired_turns as paired
from .paired_turns import pilot,scene,sim,score

ROOT = Path('artifacts/cl976_turn_replay')
MODES = ('original','learned','constant','future')
STEP = 360/4096


def feature(axis,now,du,previous):
    note = now['readout']
    h = math.floor(note['h']) if note else -1
    return f"{axis}/{h}/{int(bool(now['effect']['cue']))}/{int(du*previous<0)}/{int(abs(du)>4)}"


def fraction(old,now,after):
    u = now-old
    return max(0.,min(1.,(now-after)/u)) if u else 0.


def samples(block):
    for i in range(2,len(block)-1):
        row = block[i]
        if row['effect']['n']<2:
            continue
        for j in (1,2,3):
            a,b,c,d = (r['issued'][j]/STEP for r in block[i-2:i+2])
            if c!=b:
                yield feature(j,row,c-b,b-a),fraction(b,c,d),abs(c-b)


def train(records):
    values = defaultdict(list)
    for row in records:
        for k,v,size in row['samples']:
            values[k].append(v)
    return dict(bins={k:[sum(v),len(v)] for k,v in sorted(values.items())},
                constant=mean(x for v in values.values() for x in v))


def forecast(model,k):
    total,n = model['bins'].get(k,(0,0))
    return total/(n+2)


def tape(block,model,mode):
    raw = np.rint(np.array([v['issued'] for v in block])/STEP).astype(int)
    out = raw.copy()
    if mode!='original':
        for i in range(2,len(block)):
            if block[i]['effect']['n']<2:
                continue
            for axis in (1,2,3):
                a,b = out[i-2:i,axis]
                c = b+int(np.clip(raw[i,axis]-b,-8,8))
                k = feature(axis,block[i],c-b,b-a)
                if mode=='learned':
                    weight = forecast(model,k)
                elif mode=='constant':
                    weight = model['constant']
                else:
                    assert mode=='future'
                    weight = fraction(b,c,raw[i+1,axis]) if i+1<len(block) else 0.
                out[i,axis] = c-int(np.sign(c-b))*math.floor(abs(c-b)*weight+.5)
    assert abs(np.diff(out,axis=0)).max()<=8 and abs(out).max()<=34
    return (out*STEP).tolist()


def rapid_times(x):
    speed = np.diff(x)*30
    use = np.flatnonzero(abs(speed)>3)
    turns = use[1:][np.diff(np.sign(speed[use]))!=0]+1
    return turns,turns[1:][np.diff(turns)<=3]


def timing(block):
    turns,_ = rapid_times([r['issued'][1] for r in block])
    _,fast = rapid_times([r['measured'][1] for r in block])
    new = [i for i in range(1,len(block)) if block[i]['effect']['n']>block[i-1]['effect']['n']]
    cues = [i for i,t in enumerate(block) if t['effect']['cue']]
    def lag(i,events):
        return next((int(i-j) for j in reversed(events) if j<i),None)
    return [dict(i=int(i),turn=lag(i,turns),cue=lag(i,cues),confirm=lag(i,new),
                 late=block[i]['effect']['n']>=2) for i in fast]


def replay(r,actuator,model):
    block = paired.extract(r)
    if not block:
        return None
    prefix = r['prefix']['prep']+r['trace'][:block[0]['i']-r['trace'][0]['i']]
    assert len(prefix)+len(block)<=len(r['prefix']['prep'])+len(r['trace'])
    assigned = ('quiet','plus','minus')[r['sign']]
    out = dict(seed=r['seed'],sign=r['sign'],samples=list(samples(block)),events=timing(block),arms={})
    for mode in MODES if model else ('original',):
        commands = tape(block,model,mode)
        u = [t['issued'] for t in prefix]+commands
        actuator.stdin.write(json.dumps(u)+'\n')
        actuator.stdin.flush()
        y = json.loads(actuator.stdout.readline())
        traces = {k:[dict(measured=a,issued=b) for a,b in zip(v[len(prefix):],commands,strict=True)]
                  for k,v in y.items()}
        if mode=='original':
            assert commands==[t['issued'] for t in block]
            assert traces[assigned]==[dict(measured=t['measured'],issued=t['issued']) for t in block]
            assert len(out['events'])==paired.changes(np.array([t['measured'][1] for t in block]))['fast']
        out['arms'][mode] = {k:paired.measure(v,'measured') for k,v in traces.items()}
        out['arms'][mode].update(assigned=out['arms'][mode][assigned],issued=paired.measure(traces[assigned],'issued'))
    return out


def run(root,role,model,files):
    archive = root/'results.json'
    files.add(archive)
    pins = json.loads(archive.read_text())['pins']
    records = []
    for g in range(4):
        mech = 'alternate' if scene.job.run.alternate(g) else 'original'
        path = root/f'part-{g}.json.gz'
        assert score.base.digest(path)==pins[str(path)]
        files.add(path)
        with subprocess.Popen(['node',str(score.audit.PLANT),mech],stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE,text=True) as actuator:
            for r in sim.play.read(path):
                if r['role']==role and r['level'] is not None:
                    result = replay(r,actuator,model)
                    if result:
                        records.append(dict(result,g=g))
        assert actuator.returncode==0
    return records


def summary(records):
    out = {}
    for mode,views in records[0]['arms'].items():
        out[mode] = {k:paired.totals([r['arms'][mode][k] for r in records]) for k in views}
    fast = [v for r in records for v in r['events']]
    def count(k):
        return sum(v[k] is not None and v[k]<=3 for v in fast)
    return dict(motion=out,events=len(fast),late=sum(v['late'] for v in fast),
                within={k:count(k) for k in ('cue','confirm','turn')})


def grade(training,test,model):
    errors = defaultdict(list)
    for r in test:
        for k,v,size in r['samples']:
            for mode,y in dict(zero=0.,constant=model['constant'],learned=forecast(model,k)).items():
                errors[mode].append((v-y)**2)
    mse = {k:mean(v) for k,v in errors.items()}
    panel = summary(test)
    a,b = [panel['motion'][k]['assigned'] for k in ('learned','original')]
    checks = dict(forecast=mse['learned']<min(mse['zero'],mse['constant']),fast=a['fast']<=.9*b['fast'],
                  turns=a['turns']<=b['turns'],jerk=a['jerk']<=b['jerk'],travel=a['travel']>=.9*b['travel'])
    return dict(prior=summary(training),test=panel,mse=mse,n=len(errors['zero']),checks=checks,
                groups=[summary([r for r in test if r['g']==g]) for g in range(4)])


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(paired.__file__),Path(paired.motion.__file__),score.audit.PLANT}
    train_rows = run(pilot.ROOT,'broad',None,files)
    model = train(train_rows)
    test_rows = run(scene.ROOT,'combined',model,files)
    report = grade(train_rows,test_rows,model)
    report.update(model=model,training=train_rows,testing=test_rows,cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(report,allow_nan=False)+'\n')
    print(report['mse'],report['checks'],report['n'],report['cpu'])
    for k in ('prior','test'):
        a = report[k]
        print(k,a['events'],a['late'],a['within'])
        for mode,v in a['motion'].items():
            print(mode,[(u,*(round(w[z],2) for z in ('turns','fast','jerk','travel')),
                         round(w['rates']['shoulder']['fast'],2)) for u,w in v.items()])


if __name__=='__main__':
    main()
