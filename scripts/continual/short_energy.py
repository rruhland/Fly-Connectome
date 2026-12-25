"""CL1084. Fixed-contact sensitivity to normal velocity, evaluator only."""
from pathlib import Path
from statistics import median
from time import process_time
import gzip
import json
import subprocess
import numpy as np
from .position_response import digest

ROOT = Path('artifacts/cl1084_short_energy')
DT = 1/600
GRAVITY = 9.81
SOURCES = ('local','mean','last','constant')


def tick(t):
    return int(np.ceil(t/DT-1.e-8))


def launch(t):
    # At a split step gravity was already applied before contact. The
    # remaining partial step has none. Subsequent steps start with gravity.
    tail = max(0.,tick(t)-t/DT)
    m = np.arange(1,180)
    required = (.045/DT+.5*GRAVITY*DT*m*(m+1))/(m+tail)
    return float(required.min())


def evaluate(row):
    info = dict(seed=row['seed'],level=row['level'],started=any(t['obs']['allowed'] for t in row['trace']))
    hits = row['contacts']
    if len(hits)<2:
        return info
    a,b = hits[:2]
    v = np.array(a['outgoing'])
    v[2] -= (tick(b['time'])-tick(a['time']))*GRAVITY*DT
    impulse = np.array(b['outgoing'])-v
    norm = np.linalg.norm(impulse)
    n = impulse/norm
    e = row['level']
    assert n[2]>.9 and abs(norm-(1+e)*(b['speed']-v@n))<1.e-8
    target = launch(b['time'])
    speed = b['speed']+(target-b['outgoing'][2])/((1+e)*n[2])
    active = b['speed']>.05 and b['rise']>=.045
    assert not active or b['speed']+1.e-8>=max(.05,speed)
    return dict(info,actual=b['speed']*1000,minimum=float(max(.05,speed)*1000),
                incoming=-v[2]*1000,active=active,above=b['speed']>.05,rise=b['rise']*1000,
                launch=b['outgoing'][2]*1000,target=target*1000)


def grade(rows,cap):
    scores = []
    for e in (.45,.53,.61,.69):
        v = [r for r in rows if r['level']==e and r['started']]
        valid = [r for r in v if 'actual' in r]
        entry = dict(level=e,starts=len(v),contacts=len(valid),active=sum(r['active'] for r in valid),
                     above=sum(r['above'] for r in valid),over=sum(r['minimum']>cap for r in valid))
        if valid:
            entry.update({k:median(r[k] for r in valid) for k in ('actual','minimum','rise','incoming')})
        scores.append(entry)
    return scores


def main():
    start = process_time()
    motor = Path('scripts/continual/common_lift.cjs')
    cap = float(subprocess.check_output(['node','-e',f'console.log(require("./{motor}").steady*1000)']))
    files = {ROOT/'PROTOCOL.md',Path(__file__),motor,*[motor.with_name(k) for k in
             ('face_response.cjs','execution_memory.cjs','causal_impact.cjs','flexible_desk.py','exposure_score.py')]}
    groups = {k:[] for k in SOURCES}
    for n in (1082,1083):
        root = next(Path('artifacts').glob(f'cl{n}_*'))
        for i in range(4):
            p = root/f'part-{i}.json.gz'
            files.add(p)
            with gzip.open(p) as f:
                for r in json.load(f):
                    if r['role'] in groups and r['level'] is not None:
                        groups[r['role']].append(evaluate(r))
    assert all(len(rows)==32 for rows in groups.values())
    scores = {k:grade(v,cap) for k,v in groups.items()}
    result = dict(groups=groups,scores=scores,cap=cap,cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(cap,result['cpu'])
    for k,v in scores.items():
        print(k,[(r['contacts'],r['active'],r['above'],r['over'],round(r['minimum']),round(r['actual'])) for r in v])


if __name__=='__main__':
    main()
