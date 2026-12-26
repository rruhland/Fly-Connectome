"""CL1366. Physical sensitivity to residual time on the public motor inputs."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import travel_practice as previous, residual_motion_score as ref

ROOT = Path('artifacts/cl1366_strike_phase')
GRID = np.arange(-2.,2.25,.5)
PAIRS = np.array([(0.,0.),*((i,j) for v in GRID if v!=0 for i,j in ((v,0.),(0.,v),(v,v)))])
motor = previous.parent.prior


def commands(r,w,shifts):
    p = np.array(r['params'])
    o = p[111:114]
    a = np.asarray(r['response'])
    if a.ndim==2:
        a = a[:,:3].sum(axis=1)
    lo,hi = np.maximum(-34,-34-o),np.minimum(34,34-o)
    tape = r['commands'][0]
    out = np.broadcast_to(tape,(len(shifts),len(tape),5)).copy()
    u = np.zeros((len(shifts),3))
    v = u.copy()
    timing,prior,phase = r['time'],.55,0
    for j in range(r.get('lock',0),r['length']):
        if r['update'] and j==r['update'][0]:
            _,timing,prior = r['update']
            phase = 1
        h = timing-j
        if h< -10:
            break
        x = np.exp(-.5*((np.arange(-9,10,2)-h-shifts[:,phase,None])/1.75)**2)
        drive = x@(w[:10]+np.clip((prior-.61)/.09,-2.,2.)*w[10:20]+np.clip((r['incoming']-2.1)/.35,-2.,2.)*w[20:30])
        z = drive[:,None]+np.clip((a-.45)/.32,-1.5,1.5)*(x@w[30:40])[:,None]
        mean = u.mean(axis=1,keepdims=True)
        d = z+w[40]*mean/18+w[41]*(u-mean)/12+w[42]*v/8+w[43]*o/18
        diff = np.clip(np.floor(d+.5),np.maximum(-8,v-7),np.minimum(8,v+7))
        y = np.clip(u+diff,lo,hi)
        out[:,j,1:4] = y+o
        v,u = y-u,y
    out[:,j+int(h>=-10):,1:4] = (u+o)[:,None]
    return out


def evaluate(test,r,w):
    p = np.asarray(r['params'])
    u = commands(r,w,PAIRS)
    original = motor.act(r,w[None],.55,r['time'],r['update'])[0]
    np.testing.assert_array_equal(u[0],original)
    first = r['time']-60*r['incoming']*.55/motor.G
    d = dict(seed=r['seed'],offer=r['offer'],group=r['group'],level=r['level'],incoming=r['incoming'],
             time=r['time'],cut=p[107],first=first,update=r['update'],body=np.asarray(r['response']).tolist())
    for tag,amount in [('normal',0.),('limited',1.)]:
        hit = test(p,previous.internal(u,p[111],amount))
        power = np.cumprod((hit[:,1:4,0]>.05)&(hit[:,1:4,1]>=.045),axis=1)
        d[tag] = dict(runs=power.sum(axis=1).tolist(),contacts=hit[:,:3].tolist())
    return d


def index(value):
    return int(np.argmin(np.square(PAIRS-np.clip(value,-2.,2.)).sum(axis=1)))


def summarize(rows):
    wins = np.array([[r[k]['runs'] for r in rows] for k in ('normal','limited')])
    robust = wins.min(axis=0)
    baseline = int(robust[:,0].sum())
    def best(group):
        return int(sum(robust[[i for i,r in enumerate(rows) if group(r)==g]].sum(axis=0).max()
                       for g in {group(r) for r in rows}))
    def oracle(hit):
        out = []
        for r in rows:
            t = r['normal']['contacts'][0][hit][3]
            residual = 30*t-r['cut']-(r['time'] if hit else r['first'])
            out.append(index([residual,residual]) if t>0 else 0)
        return int(robust[np.arange(len(rows)),out].sum())
    stat = dict(n=len(rows),base=baseline,fixed=int(robust.sum(axis=0).max()),
                level=best(lambda r:r['level']),room=best(lambda r:(r['panel'],r['group'])),
                release=int(robust.max(axis=1).sum()),first=oracle(0),second=oracle(1),
                total=wins.sum(axis=1).tolist(),pairs=(wins>=2).sum(axis=1).tolist(),common=robust.sum(axis=0).tolist())
    for name,mask in [('early',PAIRS[:,1]==0),('later',PAIRS[:,0]==0),('both',PAIRS[:,0]==PAIRS[:,1])]:
        stat[name] = int(robust[:,mask].max(axis=1).sum())
    return stat


def main():
    start = process_time()
    src = previous.ROOT/'results.json'
    earlier = json.loads(src.read_text())
    files = {src,ROOT/'PROTOCOL.md',Path(__file__),*map(Path,earlier['pins'])}
    w = np.array(json.loads(previous.MODEL.read_text())['models']['smooth']['w'])
    rows,groups = [],{k:[] for k in ref.PANELS}
    with ref.newer.fork.runtime() as test:
        for name,r,_ in ref.packets(files):
            row = dict(evaluate(test,r,w),panel=name)
            old = earlier['groups'][name][len(groups[name])]
            for k in ('normal','limited'):
                assert row[k]['runs'][0]==old[k]['runs'][3]
            rows.append(row)
            groups[name].append(row)
    stats = {}
    for name,group in dict(groups,all=rows,weak=[r for r in rows if r['level']<.6]).items():
        s = stats[name] = summarize(group)
        print(name,{k:v for k,v in s.items() if isinstance(v,int)})
    d = dict(stats=stats,rows=rows,shifts=PAIRS.tolist(),cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
