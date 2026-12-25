"""CL1045. Decompose the signed response of the implied and issued movements."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import centered_lift as run,mode_play as fit,rate_debt as rates
from .camera_carry_score import load,score,sim

ROOT = Path('artifacts/cl1045_response_sign')
STEP = 360/4096
LIMIT = 34*STEP


def issue(old,origin,du):
    change = np.floor(du/STEP+.5).clip(-8,8)*STEP
    relative = (old+change-origin).clip(-LIMIT,LIMIT)
    return (relative+origin).clip(-LIMIT,LIMIT)-old


def impulse(weights,tap,h):
    def gain(w,lever):
        v = np.convolve(w,tap)
        return 30*lever*np.interp(h-.5,np.arange(-1,len(v)+1),np.r_[0.,v,0.])
    return np.array([gain(w,g) for w,g in zip(weights,rates.LEVER,strict=True)])


def inspect(a,old,origin,tap):
    h = a['h']
    cols = rates.columns(a['weights'],h).reshape(-1,5)
    loads = np.r_[a['aim'],np.repeat(a['demand'],4)]-a['pending']
    ridge = np.diag([.35**2]+[.016**2*4]*4)
    inv = cols@np.linalg.inv(cols.T@cols+ridge)
    x = inv@loads
    prior = inv@(loads+np.r_[0.,np.repeat(a['shift'],4)])
    step = issue(old,origin,x[:3])
    diff = step-issue(old,origin,prior[:3])
    def clip(v):
        return v.clip(-8*STEP,8*STEP)
    speed = cols[:,1:].mean(axis=1)*1000
    values = [float(diff@impulse(a['weights'],tap,h+k)) for k in (-1,0,1)]
    return dict(h=h,shift=1000*a['shift'],raw=float((x-prior)@speed),
                bounded=float((clip(x)-clip(prior))@speed),first=float(diff@speed[:3]),
                local=values,delta=(diff/STEP).tolist()),step


def records(r):
    tap = np.diff(np.r_[0.,fit.kernel(r['tool_mode']),0.])
    tap[0] += 1
    origin = np.array(r['prefix']['origin'][1:4])
    old = origin
    out = []
    for v in r['trace']:
        a,e = v['readout'],v['effect']
        actual = np.array(v['issued'][1:4])
        if a:
            d,step = inspect(a,old,origin,tap)
            assert np.array_equal(old+step,actual)
            d['third'] = 2<=a['h']<=5 and bool((e['n']==1 and e['cue']) or (e['n']==2 and not e['cue']))
            out.append(dict(i=v['i'],**d))
        old = actual
    return out


def pair(r):
    return len(r['contacts'])>=3 and all(h['speed']>.05 and h['rise']>=.045 for h in r['contacts'][1:3])


def summarize(rows,third):
    obs = [(r['seed'],d) for r in rows for d in r['checks'] if not third or d['third']]
    more = [(s,d) for s,d in obs if d['shift']<0 and d['raw']>1.e-8]
    reversal = [(s,d) for s,d in more if d['bounded']< -1.e-8 and d['first']< -1.e-8]
    return dict(offers=len(rows),reads=len(obs),more=len(more),
                bounded=sum(d['bounded']< -1.e-8 for s,d in more),
                first=sum(d['first']< -1.e-8 for s,d in more),both=len(reversal),
                seeds=sorted({s for s,d in reversal}),
                own=[sum(d['local'][i]< -1.e-8 for s,d in reversal) for i in range(3)])


def grade(rows):
    parts = {}
    for role in run.ROLES:
        seq = [r for r in rows if r['role']==role]
        parts[role] = dict(all=summarize(seq,False),third=summarize(seq,True),
                           groups={k:summarize([r for r in seq if r['status']==k],True)
                                   for k in ('gain','loss','kept','neither')})
    return parts


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    ref = load(run.ROOT/'results.json',files)
    files.update(map(Path,ref['pins']))
    rows = []
    for g in range(4):
        before = {r['seed']:pair(r) for r in sim.play.read(run.base.path(g)) if r['role']=='startup'}
        for r in sim.play.read(run.path(g)):
            if r['offer'] and r['level']:
                status = ('neither','gain','loss','kept')[2*before[r['seed']]+pair(r)]
                rows.append(dict(seed=r['seed'],role=r['role'],status=status,checks=records(r)))
    result = dict(rows=rows,parts=grade(rows),cpu=process_time()-begin,
                  pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['parts'],result['cpu'])


if __name__=='__main__':
    main()
